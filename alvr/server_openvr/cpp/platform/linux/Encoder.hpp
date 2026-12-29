#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include <ALVR-common/packet_types.h>
#include "EncodePipeline.h"
#include "EncodePipelineIntelVAAPI.h"
#include "EnvConfig.hpp"
#include "Renderer.hpp"

#include "alvr_server/IDRScheduler.h"
#include "alvr_server/Settings.h"
#include "alvr_server/bindings.h"
#include <unistd.h>

namespace alvr {

// TODO: Move to source file
template <typename... T>
concept floats = (std::is_same_v<float, T> && ...);

template <typename... T>
auto makeSpecs(T... args)
    requires floats<T...>
{
    render::PipelineCreateInfo info {};

    constexpr auto Size = sizeof(float);
    u32 index = 0;

    // NOTE: This only works with little endian (but what pcvr target is big endian anyway)
    auto put = [&](float data) {
        std::array<u8, Size> arr;
        memcpy(arr.data(), reinterpret_cast<u8*>(&data), arr.size());

        auto const offset = static_cast<u32>(info.specData.size());
        info.specData.insert(info.specData.end(), arr.begin(), arr.end());
        info.specs.push_back({
            .constantID = index,
            .offset = offset,
            .size = Size,
        });
        ++index;
    };

    (put(args), ...);

    return info;
}

inline auto makeColorCorrection(Settings const& settings, vk::Extent2D extent) {
    // The order of this needs to be kept in sync with the shader!
    // clang-format off
    auto info = makeSpecs(
        (float)extent.width,
        (float)extent.height,
        settings.m_brightness,
        settings.m_contrast + 1.f,
        settings.m_saturation + 1.f,
        settings.m_gamma,
        settings.m_sharpening);
    // clang-format on

    info.shaderData = std::vector(
        COLOR_SHADER_COMP_SPV_PTR, COLOR_SHADER_COMP_SPV_PTR + COLOR_SHADER_COMP_SPV_LEN
    );

    return info;
}

// The encoder-aligned parameters are computed on the Rust side from the
// negotiated config. The center shifts are not specialization constants: they
// can move every frame and reach the shader as push constants.
inline auto makeFoveation(Settings const& settings) {
    auto const& params = settings.m_foveatedEncoding;

    vk::Extent2D outSize {
        .width = params.encodedViewResolution[0] * 2,
        .height = params.encodedViewResolution[1],
    };

    // The order of this needs to be kept in sync with the shader!
    // clang-format off
    auto info = makeSpecs(
        params.viewRatio[0],
        params.viewRatio[1],
        params.centerSize[0],
        params.centerSize[1],
        params.edgeRatio[0],
        params.edgeRatio[1]);
    // clang-format on

    info.shaderData
        = std::vector(FFR_SHADER_COMP_SPV_PTR, FFR_SHADER_COMP_SPV_PTR + FFR_SHADER_COMP_SPV_LEN);

    return std::tuple(info, outSize);
}

// A SteamVR layer as the direct mode component sees it: shared texture
// handles per eye (0 = the first layer's set, already imported by the
// renderer) and the composition parameters.
struct LayerRef {
    u64 left = 0;
    u64 right = 0;
    render::ComposeParams params;
};

class Encoder {
    vk::Extent2D outExtent;

    // Built on first use, on the GPU SteamVR renders on (see selectDevice).
    Optional<VkContext> vkCtxOpt;

    Optional<render::Renderer> renderer;

    std::unique_ptr<EncodePipeline> encoder;
    std::unique_ptr<VkFrame> frame;
    bool encoderMissingLogged = false;
    IDRScheduler idrScheduler;

    // quad.comp, color.comp and ffr.comp all carry the warp fold; Renderer
    // applies it on the final pass only.
    bool warpCapableChain = true;

    // Format of the swap textures the renderer was built for.
    vk::Format inputFormat = vk::Format::eUndefined;

    VkContext& ctx() { return vkCtxOpt.get(); }

    void destroyContext() {
        if (vkCtxOpt.hasValue()) {
            vkCtxOpt.get().destroy();
            vkCtxOpt.reset();
        }
    }

    // Direct mode gives no hint about which GPU SteamVR uses, and a texture
    // from one GPU cannot be imported on another. Taking the first device, as
    // before, picks the integrated GPU on most laptops while SteamVR renders
    // on the discrete one, which leaves the headset black. Try the devices in
    // order and keep the first that can import the swap textures.
    void selectDevice(render::RendererCreateInfo const& rendererCI) {
        if (vkCtxOpt.hasValue() && render::canImportInputImages(ctx(), rendererCI)) {
            return;
        }
        destroyContext();

        for (auto idx : VkContext::candidateDeviceIndices()) {
            try {
                vkCtxOpt.emplace(idx);
            } catch (std::exception const& e) {
                Warn("Could not create Vulkan context on device %u: %s\n", idx, e.what());
                continue;
            }
            if (render::canImportInputImages(ctx(), rendererCI)) {
                Info(
                    "Encoding on Vulkan device %u: %s\n",
                    idx,
                    ctx().physDev.getProperties().deviceName.data()
                );
                return;
            }
            Info("Vulkan device %u cannot import SteamVR textures, trying the next one\n", idx);
            destroyContext();
        }

        throw std::runtime_error(
            "no Vulkan device can import SteamVR's textures. On a laptop with two GPUs, run "
            "SteamVR on the discrete GPU (for NVIDIA: prime-run or "
            "__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia in its launch options)"
        );
    }

public:
    Encoder() = default;

    void createImages(render::RendererCreateInfo rendererCI) {
        // The old pipeline and frame reference the old renderer's output, and
        // possibly another device, so drop them before anything else.
        if (vkCtxOpt.hasValue()) {
            ctx().dev.waitIdle();
        }
        encoder.reset();
        frame.reset();
        if (renderer.hasValue()) {
            renderer.get().destroy(ctx());
            renderer.reset();
        }

        selectDevice(rendererCI);
        auto& vkCtx = ctx();

        auto const& settings = Settings_Instance();

        vk::Extent2D inExtent {
            .width = rendererCI.inputEyeExtent.width * 2,
            .height = rendererCI.inputEyeExtent.height,
        };

        std::vector<render::PipelineCreateInfo> pipeCIs;

        bool serverUpscaler = settings->m_enableServerUpscaler;
        int upscalerMode = int(settings->m_serverUpscalerMode); // 0 = FSR1, 1 = CAS
        if (const char* envUp = std::getenv("ALVR_SERVER_UPSCALER"); envUp != nullptr) {
            std::string s(envUp);
            std::transform(
                s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); }
            );
            if (s == "fsr1" || s == "1") {
                serverUpscaler = true;
                upscalerMode = 0;
            } else if (s == "cas" || s == "cas_scale") {
                serverUpscaler = true;
                upscalerMode = 1;
            } else {
                serverUpscaler = false;
            }
        }
        if (serverUpscaler && settings->m_enableFoveatedEncoding) {
            Warn("Server spatial upscaler is disabled while foveated encoding (FFR) is enabled.\n");
            serverUpscaler = false;
        }

        if (serverUpscaler) {
            vk::Extent2D const outSize = rendererCI.outputExtent;
            long long sharpPct = settings->m_serverUpscalerSharpness;
            if (const char* envSh = std::getenv("ALVR_UPSCALER_SHARPNESS"); envSh != nullptr) {
                sharpPct = std::clamp(atoll(envSh), 0LL, 100LL);
            }
            sharpPct = std::clamp(sharpPct, 0LL, 100LL);

            if (upscalerMode == 1) {
                // Single-pass CAS scaling filter (+ optional color pass before it).
                if (settings->m_enableColorCorrection)
                    pipeCIs.push_back(makeColorCorrection(*settings, inExtent));

                float casSharp = float(sharpPct) / 100.0f;
                auto cas = makeSpecs(casSharp);
                cas.shaderData = std::vector(
                    CAS_SCALE_WARP_COMP_SPV_PTR, CAS_SCALE_WARP_COMP_SPV_PTR + CAS_SCALE_WARP_COMP_SPV_LEN
                );
                cas.usesDynamicDims = true;
                pipeCIs.push_back(std::move(cas));
            } else {
                // FSR 1: EASU into outExtent intermediate, then RCAS/color + warp.
                render::PipelineCreateInfo easu {};
                easu.shaderData = std::vector(
                    FSR1_EASU_COMP_SPV_PTR, FSR1_EASU_COMP_SPV_PTR + FSR1_EASU_COMP_SPV_LEN
                );
                easu.fullOutIntermediate = true;
                easu.usesDynamicDims = true;
                pipeCIs.push_back(std::move(easu));

                if (settings->m_enableColorCorrection) {
                    pipeCIs.push_back(makeColorCorrection(*settings, outSize));
                } else {
                    float stops = 2.0f * float(100 - sharpPct) / 100.0f;
                    float sharpLinear = std::exp2(-stops);
                    auto rcas = makeSpecs(sharpLinear);
                    rcas.shaderData = std::vector(
                        FSR1_RCAS_WARP_COMP_SPV_PTR,
                        FSR1_RCAS_WARP_COMP_SPV_PTR + FSR1_RCAS_WARP_COMP_SPV_LEN
                    );
                    rcas.usesDynamicDims = true;
                    pipeCIs.push_back(std::move(rcas));
                }
            }

            char banner[256];
            std::snprintf(
                banner,
                sizeof(banner),
                "=== SERVER UPSCALER ACTIVE algo=%s %ux%u -> %ux%u color=%d sharpness=%lld live_resize=1 ===",
                upscalerMode == 1 ? "CAS" : "FSR1",
                inExtent.width,
                inExtent.height,
                outSize.width,
                outSize.height,
                settings->m_enableColorCorrection ? 1 : 0,
                sharpPct
            );
            Warn("%s\n", banner);
            alvr::appendBuildStampFile(banner);
        } else {
            if (settings->m_enableColorCorrection)
                pipeCIs.push_back(makeColorCorrection(*settings, inExtent));

            // NOTE: This needs to be last as it needs to render into the output image
            if (settings->m_enableFoveatedEncoding) {
                auto [info, newExtent] = makeFoveation(*settings);
                rendererCI.outputExtent = newExtent;

                pipeCIs.push_back(info);
            }

            if (pipeCIs.empty()) {
                pipeCIs.push_back({
                    .shaderData = std::vector(
                        QUAD_SHADER_COMP_SPV_PTR, QUAD_SHADER_COMP_SPV_PTR + QUAD_SHADER_COMP_SPV_LEN
                    ),
                });
            }
        }
        warpCapableChain = true;

        outExtent = rendererCI.outputExtent;
        inputFormat = rendererCI.format;
        renderer.emplace(vkCtx, rendererCI, pipeCIs);
    }

    // Games and SteamVR recreate their swap textures whenever they change
    // render resolution, some every few seconds. Rebuilding the encoder for
    // each costs a stall, a new CUDA/NvEnc session and a full keyframe, which
    // can choke a USB (adb) link long enough for the connection to time out.
    // Swap only the inputs when that is enough. Returns false when a full
    // createImages + initEncoding is needed.
    bool tryReplaceInputs(render::RendererCreateInfo rendererCI) {
        if (!encoder || !renderer.hasValue() || !vkCtxOpt.hasValue()) {
            return false;
        }
        // All passes sample dynamically and derive texel offsets from
        // textureSize, so input resize no longer needs an encoder rebuild.
        // The output image and the encoder's surface format still do.
        if (render::unormFormatOf(rendererCI.format) != render::unormFormatOf(inputFormat)) {
            return false;
        }

        if (!render::canImportInputImages(ctx(), rendererCI)) {
            return false;
        }

        renderer.get().replaceInputs(ctx(), rendererCI);
        inputFormat = rendererCI.format;
        return true;
    }

    static float settingsGrainAmount() {
        auto const* s = Settings_Instance();
        float amount = s->m_enableFilmGrain ? s->m_filmGrainAmount : 0.f;
        if (const char* envG = std::getenv("ALVR_FILM_GRAIN"); envG != nullptr) {
            double pct = std::clamp(atof(envG), 0.0, 100.0);
            amount = float(pct / 100.0 * 0.10);
        }
        return amount;
    }

    static bool settingsGrainAnimate() {
        if (const char* envA = std::getenv("ALVR_FILM_GRAIN_ANIMATE"); envA != nullptr) {
            return atoi(envA) != 0;
        }
        return Settings_Instance()->m_filmGrainAnimate;
    }

    void initEncoding() {
        alvr::logBuildStamp("encoder-init");
        auto& vkCtx = ctx();

        VkPhysicalDeviceDrmPropertiesEXT drmProps = {};
        drmProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;

        VkPhysicalDeviceProperties2 deviceProps = {};
        deviceProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        deviceProps.pNext = &drmProps;
        vkGetPhysicalDeviceProperties2(vkCtx.physDev, &deviceProps);

        std::string devicePath;
        for (int i = 128; i < 136; ++i) {
            auto path = "/dev/dri/renderD" + std::to_string(i);
            int fd = open(path.c_str(), O_RDONLY);
            if (fd == -1) {
                continue;
            }
            struct stat s = {};
            int ret = fstat(fd, &s);
            close(fd);
            if (ret != 0) {
                continue;
            }
            dev_t primaryDev = makedev(drmProps.primaryMajor, drmProps.primaryMinor);
            dev_t renderDev = makedev(drmProps.renderMajor, drmProps.renderMinor);
            if (primaryDev == s.st_rdev || renderDev == s.st_rdev) {
                devicePath = path;
                break;
            }
        }
        if (devicePath.empty()) {
            devicePath = "/dev/dri/renderD128";
        }
        Info("Using device path %s", devicePath.c_str());

        // av_log_set_level(AV_LOG_DEBUG);

        auto out = renderer.get().getOutput();
        auto const* settings = Settings_Instance();

        // Intel Quick Sync toggle: ALVR renders on NVIDIA, converts to NV12 in
        // host RAM and encodes on Intel VAAPI (frees CUDA context + NVENC VRAM).
        bool wantIntel = settings->m_encodeOnIntelIGpu;
        if (const char* be = std::getenv("ALVR_ENCODER_BACKEND"); be != nullptr) {
            std::string s(be);
            if (s == "vaapi-intel" || s == "intel" || s == "qsv") {
                wantIntel = true;
            } else if (s == "nvenc" || s == "off") {
                wantIntel = false;
            }
        }
        bool fallbackNvenc
            = alvr::envBool("ALVR_INTEL_VAAPI_FALLBACK_NVENC", settings->m_intelVaapiFallbackNvenc);

        frame.reset();
        encoder.reset();

        if (wantIntel && !settings->m_forceSwEncoding && vkCtx.meta.vendor == Vendor::Nvidia) {
            if (settings->m_codec == ALVR_CODEC_AV1) {
                Warn("Intel Quick Sync has no AV1 hardware encoder on Alder Lake; using NVENC for AV1.");
            } else {
                try {
                    auto qsv = std::make_unique<alvr::EncodePipelineIntelVAAPI>(
                        vkCtx, out, outExtent.width, outExtent.height
                    );
                    Info("Using Intel Quick Sync (VAAPI) encoder on %s\n", qsv->devicePath().c_str());
                    encoder = std::move(qsv);
                } catch (std::exception const& e) {
                    Warn(
                        "Intel Quick Sync unavailable (%s).%s\n",
                        e.what(),
                        fallbackNvenc ? " Falling back to NVENC." : " Will retry Intel backend."
                    );
                    encoder.reset();
                    frame.reset();
                    if (!fallbackNvenc) {
                        throw;
                    }
                }
            }
        }

        if (!encoder) {
            frame = std::make_unique<VkFrame>(
                vkCtx, out.image.image, out.imageCI, out.size, out.image.memory, out.drm
            );
            encoder
                = EncodePipeline::Create(vkCtx, devicePath, *frame, outExtent.width, outExtent.height);
            if (!encoder) {
                throw std::runtime_error("no usable encoder for the current settings");
            }
        }
        encoderMissingLogged = false;

        idrScheduler.OnStreamStart();
    }

    // Tears down the encode pipeline so the next createImages + initEncoding
    // rebuilds from current settings. The pipeline references the frame, so
    // destroy it first. Only call this from the thread that runs present().
    void shutdown() {
        // Drain the queue before releasing the frame. Nothing on the VAAPI
        // path leaves Vulkan work in flight, but the Nvidia path signals the
        // frame's semaphore from a queue submission and will need this when
        // it comes back.
        if (vkCtxOpt.hasValue()) {
            ctx().dev.waitIdle();
        }

        encoder.reset();
        frame.reset();
        if (renderer.hasValue()) {
            renderer.get().destroy(ctx());
            renderer.reset();
        }
        encoderMissingLogged = false;
    }

    // waitFds are sync_file fds the render submission must wait on before
    // sampling the eye textures; ownership transfers here on every path.
    // Extra-layer texture cache, forwarded to the renderer. All three are
    // no-ops (import closes the fd) while no renderer exists.
    bool hasLayerImage(u64 key) {
        return renderer.hasValue() && renderer.get().findLayerImage(key) != nullptr;
    }
    void importLayerImage(u64 key, int fd, vk::Format format, vk::Extent2D extent) {
        if (!renderer.hasValue()) {
            close(fd);
            return;
        }
        renderer.get().importLayerImage(ctx(), key, fd, format, extent);
    }
    void evictLayerImages(std::vector<u64> const& keys) {
        if (renderer.hasValue() && !keys.empty()) {
            renderer.get().evictLayerImages(ctx(), keys);
        }
    }

    // layers, when non-null, are composed instead of copying the first layer.
    // Layers whose textures are not imported are skipped. Returns true when an
    // encoded packet was handed to VideoSend, false when the frame produced none.
    bool present(
        u32 leftIdx,
        u32 rightIdx,
        u64 targetTimestampNs,
        render::WarpParams const& warp,
        int const waitFds[2],
        std::vector<LayerRef> const* layers = nullptr
    ) {
        if (!encoder) {
            for (int e = 0; e < 2; ++e) {
                if (waitFds != nullptr && waitFds[e] >= 0) {
                    close(waitFds[e]);
                }
            }
            // Say it once instead of at frame rate.
            if (!encoderMissingLogged) {
                Error("Encoder not initialized, skipping frames until it is rebuilt.\n");
                encoderMissingLogged = true;
            }
            return false;
        }
        auto const tStart = std::chrono::steady_clock::now();
        float grainAmount = settingsGrainAmount();
        bool grainAnimate = settingsGrainAnimate();
        renderer.get().grainAmount = grainAmount;
        renderer.get().grainAnimate = grainAnimate;
        renderer.get().warpParams = warp;
        updateFoveationCenters(targetTimestampNs);
        std::vector<render::ComposeLayer> compose;
        if (layers != nullptr) {
            compose.reserve(layers->size());
            for (auto const& ref : *layers) {
                render::ComposeLayer layer { .params = ref.params };
                if (ref.left != 0 || ref.right != 0) {
                    layer.left = renderer.get().findLayerImage(ref.left);
                    layer.right = renderer.get().findLayerImage(ref.right);
                    if (layer.left == nullptr || layer.right == nullptr) {
                        continue;
                    }
                }
                compose.push_back(layer);
            }
        }
        // A lone first layer covering its whole texture is the plain copy.
        auto fullBounds = [](float const b[4]) {
            return b[0] == 0.f && b[1] == 0.f && b[2] == 1.f && b[3] == 1.f;
        };
        bool const trivial = compose.size() == 1 && compose[0].left == nullptr
            && fullBounds(compose[0].params.boundsL) && fullBounds(compose[0].params.boundsR);
        renderer.get().render(
            ctx(), leftIdx, rightIdx, waitFds, compose.empty() || trivial ? nullptr : &compose
        );
        auto const tComposed = std::chrono::steady_clock::now();

        encoder->SetParams(GetDynamicEncoderParams());
        encoder->PushFrame(targetTimestampNs, idrScheduler.CheckIDRInsertion());

        alvr::FramePacket framePacket;
        if (!encoder->GetEncoded(framePacket)) {
            // No packet for this frame. Sending framePacket anyway would hand
            // uninitialized memory to the NAL parser.
            return false;
        }

        uint64_t const packetTimestamp
            = framePacket.pts != 0 ? framePacket.pts : targetTimestampNs;
        auto const now = std::chrono::steady_clock::now();
        uint64_t const presentOffsetNs = static_cast<uint64_t>(
            std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(now - tStart)
                                     .count())
        );
        uint64_t const composedOffsetNs = static_cast<uint64_t>(
            std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(now - tComposed)
                                     .count())
        );
        ReportPresent(packetTimestamp, presentOffsetNs);
        ReportComposed(packetTimestamp, composedOffsetNs);

        ParseFrameNals(
            encoder->GetCodec(),
            framePacket.data,
            framePacket.size,
            packetTimestamp,
            framePacket.isIDR
        );
        return true;
    }

    void requestIdr() { idrScheduler.InsertIDR(); }

    // True when engaging the reprojection actually warps pixels with the
    // current pass chain. Also false while the encoder has not been built.
    // Non-const because Optional::hasValue() is not const-qualified.
    bool warpCapable() { return renderer.hasValue() && warpCapableChain; }

private:
    // Eye-tracked centers when the client supplies gaze, the negotiated static
    // ones otherwise. Looked up and reported under the timestamp the frame is
    // sent with, which after a warp is the newest pose's, so the client
    // decodes the frame with the same centers it was encoded with.
    void updateFoveationCenters(u64 targetTimestampNs) {
        auto const& settings = Settings_Instance();
        if (!settings->m_enableFoveatedEncoding) {
            return;
        }

        auto const gazeCenters = GetEyeTrackedFoveationCenters(targetTimestampNs);
        auto const& centers = gazeCenters.valid ? gazeCenters.centerShifts
                                                : settings->m_foveatedEncoding.centerShifts;

        auto& shifts = renderer.get().foveationCenterShifts;
        shifts.left[0] = centers[0][0];
        shifts.left[1] = centers[0][1];
        shifts.right[0] = centers[1][0];
        shifts.right[1] = centers[1][1];

        ReportEncoderFoveationCenters(
            targetTimestampNs, shifts.left[0], shifts.left[1], shifts.right[0], shifts.right[1]
        );
    }

public:
    ~Encoder() {
        // The device dies in this body, but members are destroyed after the
        // body runs. Release the pipeline and the frame first so ~VkFrame
        // does not destroy its semaphore on a dead device.
        encoder.reset();
        frame.reset();

        if (renderer.hasValue()) {
            renderer.get().destroy(ctx());
            renderer.reset();
        }

        destroyContext();
    }
};

}
