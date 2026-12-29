#include "EncodePipeline.h"

#include <ALVR-common/packet_types.h>
#include <string>

#include "EncodePipelineNvEnc.h"
#include "EnvConfig.hpp"
#include "EncodePipelineSW.h"
#include "EncodePipelineVAAPI.h"
#include "alvr_server/Logger.h"
#include "alvr_server/bindings.h"
#include "ffmpeg_helper.h"

extern "C" {
#include <libavcodec/avcodec.h>
}

// TODO: Uninheritance this
void alvr::EncodePipeline::SetParams(FfiDynamicEncoderParams params) {
    if (params.updated) {
        float framerate = params.framerate > 0 ? params.framerate : 90.f;
        encoder_ctx->bit_rate = params.bitrate_bps;
        encoder_ctx->framerate = AVRational { int(framerate * 1000), 1000 };
        encoder_ctx->rc_buffer_size = encoder_ctx->bit_rate / framerate;
        encoder_ctx->rc_max_rate = encoder_ctx->bit_rate;
        encoder_ctx->rc_initial_buffer_occupancy = encoder_ctx->rc_buffer_size;
    }
}

std::unique_ptr<alvr::EncodePipeline> alvr::EncodePipeline::Create(
    alvr::VkContext& vk_ctx,
    std::string devicePath,
    VkFrame& input_frame,
    /* VkFrameCtx &vk_frame_ctx,  */ uint32_t width,
    uint32_t height
) {
    using alvr::Vendor;
    auto const vendor = vk_ctx.meta.vendor;
    if (Settings_Instance()->m_forceSwEncoding == false) {
        if (vendor == Vendor::Nvidia) {
            try {
                alvr::HWContext hwCtx(vk_ctx);
                auto nvenc = std::make_unique<alvr::EncodePipelineNvEnc>(
                    hwCtx, vk_ctx, input_frame, width, height
                );
                Info("Using NvEnc encoder");
                return nvenc;
            } catch (std::exception& e) {
                // The CUDA hint misled when the real cause was a full GPU: the
                // driver's libcuda (nvidia-utils) is all NvEnc needs, and
                // installing the CUDA toolkit changes nothing then.
                std::string what = e.what();
                bool outOfMemory = what.find("allocate memory") != std::string::npos
                    || what.find("OutOfDeviceMemory") != std::string::npos
                    || what.find("Generic error in an external library") != std::string::npos;
                // Warn, not Error: Error() in ALVR pops a modal dialog via show_e().
                // Encoder creation is retried automatically, so keep it non-modal.
                Warn(
                    "Failed to create NvEnc encoder: %s\n%s",
                    e.what(),
                    outOfMemory
                        ? "The GPU is most likely out of video memory (the game or SteamVR is "
                          "using it). Lower the resolution or the game's texture quality."
                        : "Make sure the NVIDIA driver's CUDA library (libcuda.so, part of "
                          "nvidia-utils) is installed."
                );
            }
        } else if (vendor == Vendor::Amd || vendor == Vendor::Intel) {
            try {
                alvr::HWContext hwCtx(vk_ctx);
                auto vaapi = std::make_unique<alvr::EncodePipelineVAAPI>(
                    hwCtx, devicePath, vendor, input_frame, width, height
                );
                Info("Using VAAPI encoder");
                return vaapi;
            } catch (std::exception& e) {
                Error(
                    "Failed to create VAAPI encoder: %s\nPlease make sure you have installed VAAPI "
                    "runtime.",
                    e.what()
                );
            }
        } else {
            Info("No hardware encoder is supported for this GPU, using the software encoder");
        }
    }

    // Software fallback is opt-in: silently switching a H.264 stream to CPU x264
    // makes lag look like a network problem, and x264 cannot encode HEVC/AV1 at all.
    bool allowFallback
        = alvr::envBool("ALVR_SW_FALLBACK", Settings_Instance()->m_swAllowFallback);
    if (!allowFallback || Settings_Instance()->m_codec != ALVR_CODEC_H264) {
        Warn(
            "Hardware encoder unavailable and software fallback is %s (codec %d). "
            "Lower resolution/VRAM use; encoder setup will be retried automatically.",
            allowFallback ? "not supported for this codec" : "disabled",
            int(Settings_Instance()->m_codec)
        );
        return nullptr;
    }

    try {
        auto sw = std::make_unique<alvr::EncodePipelineSW>(
            vk_ctx, input_frame.image(), vk::Format(input_frame.format()), width, height
        );
        Info("Using software (x264) encoder");
        return sw;
    } catch (std::exception& e) {
        Error("Failed to create software encoder: %s", e.what());
    }
    return nullptr;
}

alvr::EncodePipeline::~EncodePipeline() {
    av_packet_free(&encoder_packet);
    avcodec_free_context(&encoder_ctx);
}

bool alvr::EncodePipeline::GetEncoded(FramePacket& packet) {
    av_packet_free(&encoder_packet);
    encoder_packet = av_packet_alloc();
    int err = avcodec_receive_packet(encoder_ctx, encoder_packet);
    if (err != 0) {
        av_packet_free(&encoder_packet);
        if (err == AVERROR(EAGAIN)) {
            return false;
        }
        throw alvr::AvException("failed to encode", err);
    }
    packet.data = encoder_packet->data;
    packet.size = encoder_packet->size;
    packet.pts = encoder_packet->pts > 0 ? uint64_t(encoder_packet->pts) : 0;
    packet.isIDR = (encoder_packet->flags & AV_PKT_FLAG_KEY) != 0;
    return true;
}

int alvr::EncodePipeline::GetCodec() { return Settings_Instance()->m_codec; }
