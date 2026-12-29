#include "EncodePipelineIntelVAAPI.h"

#include "EnvConfig.hpp"
#include "alvr_server/Logger.h"
#include "alvr_server/bindings.h"
#include <ALVR-common/packet_types.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/dict.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vaapi.h>
#include <libavutil/opt.h>
}

namespace {

// ALVR's direct-mode fork never registers an av_log callback, so FFmpeg's and
// libva's own error messages ("vaInitialize failed ...", dlopen errors) went only
// to vrserver's stderr. Forward warnings/errors to ALVR Warn() (non-modal) and
// /tmp/alvr-tuning-build.log so VAAPI failures are diagnosable from logs.
void ffmpegLogBridge(void*, int level, const char* fmt, va_list args) {
    if (level > AV_LOG_WARNING) {
        return;
    }
    char buf[1024];
    int n = std::vsnprintf(buf, sizeof(buf), fmt, args);
    if (n <= 0) {
        return;
    }
    std::string msg(buf, std::min<size_t>(size_t(n), sizeof(buf) - 1));
    while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r')) {
        msg.pop_back();
    }
    if (msg.empty()) {
        return;
    }
    std::string full = "FFmpeg/libva: " + msg;
    Warn("%s", full.c_str());
    alvr::appendBuildStampFile(full.c_str());
}

void ensureFfmpegLogBridge() {
    static std::once_flag once;
    std::call_once(once, [] {
        av_log_set_level(AV_LOG_WARNING);
        av_log_set_callback(ffmpegLogBridge);
    });
}

std::string avErrorString(int err) {
    char buf[AV_ERROR_MAX_STRING_SIZE] { };
    av_strerror(err, buf, sizeof(buf));
    return std::string(buf);
}

void atomicMaxU64(std::atomic<uint64_t>& slot, uint64_t val) {
    uint64_t prev = slot.load(std::memory_order_relaxed);
    while (val > prev && !slot.compare_exchange_weak(prev, val, std::memory_order_relaxed)) { }
}

std::string pickIntelNode() {
    const char* envNode = std::getenv("ALVR_INTEL_VAAPI_DEVICE");
    if (envNode != nullptr && *envNode != '\0') {
        return std::string(envNode);
    }
    for (int n = 128; n < 256; ++n) {
        std::ifstream vendorFile("/sys/class/drm/renderD" + std::to_string(n) + "/device/vendor");
        if (!vendorFile.good()) {
            continue;
        }
        std::string vendor;
        vendorFile >> vendor;
        if (vendor == "0x8086") {
            return "/dev/dri/renderD" + std::to_string(n);
        }
    }
    throw std::runtime_error(
        "No Intel DRM render node found (PCI vendor 0x8086). Set ALVR_INTEL_VAAPI_DEVICE "
        "explicitly."
    );
}

uint32_t findHostMemoryType(alvr::VkContext const& ctx, uint32_t typeBits) {
    auto props = ctx.physDev.getMemoryProperties();
    vk::MemoryPropertyFlags coherent
        = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    vk::MemoryPropertyFlags cached = coherent | vk::MemoryPropertyFlagBits::eHostCached;

    // 1. CPU-cacheable coherent system RAM: CPU reads (av_hwframe_transfer_data)
    //    run at RAM speed. Reading from NVIDIA's DEVICE_LOCAL host-visible BAR
    //    over PCIe is uncached/WC and can take 100+ ms for a 10 MB NV12 frame.
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if (!(typeBits & (1u << i))) {
            continue;
        }
        if ((props.memoryTypes[i].propertyFlags & cached) == cached) {
            return i;
        }
    }
    // 2. Any coherent host-visible RAM (even if not marked HOST_CACHED).
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if (!(typeBits & (1u << i))) {
            continue;
        }
        if ((props.memoryTypes[i].propertyFlags & coherent) == coherent
            && !(props.memoryTypes[i].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
            return i;
        }
    }
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if (!(typeBits & (1u << i))) {
            continue;
        }
        if ((props.memoryTypes[i].propertyFlags & coherent) == coherent) {
            return i;
        }
    }
    return UINT32_MAX;
}

int h264ProfileOf(int alvrProfile) {
    switch (alvrProfile) {
    case 1:
        return AV_PROFILE_H264_MAIN;
    case 2:
        return AV_PROFILE_H264_BASELINE;
    default:
        return AV_PROFILE_H264_HIGH;
    }
}

} // namespace

alvr::EncodePipelineIntelVAAPI::EncodePipelineIntelVAAPI(
    VkContext& nvidiaCtx, const render::Output& output, uint32_t width, uint32_t height
)
    : m_vkCtx(nvidiaCtx)
    , m_inputImage(output.image.image)
    , m_width(width)
    , m_height(height) {
    auto const* settings = Settings_Instance();

    m_codecId = settings->m_codec;
    if (m_codecId != ALVR_CODEC_H264 && m_codecId != ALVR_CODEC_HEVC) {
        throw std::runtime_error(
            "Intel Quick Sync backend supports H.264 and HEVC only (use NVENC for AV1)"
        );
    }
    if (m_width == 0 || m_height == 0 || (m_height % 2) != 0) {
        throw std::runtime_error("Intel Quick Sync NV12 needs a non-zero even height and width");
    }

    m_entropyCoding = settings->m_entropyCoding;
    m_h264Profile = h264ProfileOf(settings->m_h264Profile);
    m_refreshRate = settings->m_refreshRate > 0 ? settings->m_refreshRate : 90;
    m_queueDepth = static_cast<uint32_t>(
        std::clamp(envInt("ALVR_INTEL_VAAPI_QUEUE", settings->m_intelVaapiQueueDepth), 1LL, 4LL)
    );
    m_encodeWaitMs = static_cast<uint32_t>(
        std::max(0LL, envInt("ALVR_INTEL_VAAPI_WAIT_MS", settings->m_intelVaapiEncodeWaitMs))
    );
    m_compressionLevel = static_cast<int>(std::clamp(
        envInt("ALVR_INTEL_VAAPI_COMPRESSION", settings->m_intelVaapiCompressionLevel), 0LL, 7LL
    ));
    m_asyncDepth = static_cast<int>(std::clamp(
        envInt("ALVR_INTEL_VAAPI_ASYNC_DEPTH", settings->m_intelVaapiAsyncDepth), 1LL, 4LL
    ));
    m_lowPower
        = envInt("ALVR_INTEL_VAAPI_LP_MODE", settings->m_intelVaapiLowPower ? 1LL : 0LL) != 0;
    m_dropStalePackets = envInt(
                             "ALVR_INTEL_VAAPI_DROP_STALE_PACKETS",
                             settings->m_intelVaapiDropStalePackets ? 1LL : 0LL
                         )
        != 0;

    auto params = GetDynamicEncoderParams();
    int64_t initialBitrate = (params.updated && params.bitrate_bps > 0)
        ? int64_t(params.bitrate_bps)
        : int64_t(100'000'000);
    m_requestedBitrate.store(initialBitrate);
    m_requestedFramerateMilli.store(uint64_t(m_refreshRate) * 1000);

    try {
        initVulkan(output);
    } catch (...) {
        destroyVulkan();
        throw;
    }

    m_thread = std::thread(&EncodePipelineIntelVAAPI::threadMain, this);
    m_threadStarted = true;

    std::unique_lock<std::mutex> lock(m_mutex);
    m_cv.wait(lock, [this] { return m_initState != 0; });
    if (m_initState != 1) {
        std::string err = m_initError;
        lock.unlock();
        try {
            m_thread.join();
        } catch (...) { }
        m_threadStarted = false;
        destroyVulkan();
        throw std::runtime_error("Intel VAAPI init failed: " + err);
    }
}

alvr::EncodePipelineIntelVAAPI::~EncodePipelineIntelVAAPI() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_exit = true;
        m_cv.notify_all();
    }
    if (m_threadStarted && m_thread.joinable()) {
        m_thread.join();
    }
    destroyVulkan();
}

void alvr::EncodePipelineIntelVAAPI::initVulkan(const render::Output& output) {
    m_strideBytes = ((m_width + 3u) & ~3u);
    m_uvOffsetBytes = m_strideBytes * m_height;
    m_slotBytes = m_uvOffsetBytes + (m_strideBytes * m_height) / 2u;

    auto const& dev = m_vkCtx.dev;

    vk::SamplerCreateInfo samplerCI {
        .magFilter = vk::Filter::eNearest,
        .minFilter = vk::Filter::eNearest,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge,
    };
    m_sampler = dev.createSampler(samplerCI);

    vk::ImageViewCreateInfo viewCI {
        .image = m_inputImage,
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format(output.imageCI.format),
        .subresourceRange = { vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1 },
    };
    m_inputView = dev.createImageView(viewCI);

    vk::DescriptorSetLayoutBinding bindings[2] = {
        {
            .binding = 0,
            .descriptorType = vk::DescriptorType::eCombinedImageSampler,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
        },
        {
            .binding = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
        },
    };
    vk::DescriptorSetLayoutCreateInfo descLayoutCI {
        .bindingCount = 2,
        .pBindings = bindings,
    };
    m_descLayout = dev.createDescriptorSetLayout(descLayoutCI);

    vk::PushConstantRange pushRange {
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(PushConstants),
    };
    vk::PipelineLayoutCreateInfo pipeLayoutCI {
        .setLayoutCount = 1,
        .pSetLayouts = &m_descLayout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushRange,
    };
    m_pipeLayout = dev.createPipelineLayout(pipeLayoutCI);

    vk::ShaderModuleCreateInfo shaderCI {
        .codeSize = NV12_READBACK_SHADER_COMP_SPV_LEN,
        .pCode = reinterpret_cast<uint32_t const*>(NV12_READBACK_SHADER_COMP_SPV_PTR),
    };
    m_shader = dev.createShaderModule(shaderCI);

    vk::ComputePipelineCreateInfo pipeCI {
        .stage = {
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = m_shader,
            .pName = "main",
        },
        .layout = m_pipeLayout,
    };
    auto [pipeRes, createdPipe] = dev.createComputePipelines({ }, pipeCI);
    if (pipeRes != vk::Result::eSuccess) {
        throw std::runtime_error("failed to create NV12 readback compute pipeline");
    }
    m_nv12Pipe = createdPipe[0];

    vk::CommandPoolCreateInfo poolCI {
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = m_vkCtx.meta.queueFamily,
    };
    m_cmdPool = dev.createCommandPool(poolCI);

    vk::CommandBufferAllocateInfo cmdAllocCI {
        .commandPool = m_cmdPool,
        .level = vk::CommandBufferLevel::ePrimary,
        .commandBufferCount = 1,
    };
    auto cmdBufs = dev.allocateCommandBuffers(cmdAllocCI);
    m_cmdBuf = cmdBufs[0];

    vk::FenceCreateInfo fenceCI { };
    m_fence = dev.createFence(fenceCI);

    uint32_t const slotCount = std::clamp<uint32_t>(m_queueDepth + 2u, 3u, 6u);
    m_slots.resize(slotCount);
    m_freeSlots.clear();

    vk::DescriptorPoolSize poolSizes[2] = {
        { vk::DescriptorType::eCombinedImageSampler, slotCount },
        { vk::DescriptorType::eStorageBuffer, slotCount },
    };
    vk::DescriptorPoolCreateInfo descPoolCI {
        .maxSets = slotCount,
        .poolSizeCount = 2,
        .pPoolSizes = poolSizes,
    };
    m_descPool = dev.createDescriptorPool(descPoolCI);

    std::vector<vk::DescriptorSetLayout> layouts(slotCount, m_descLayout);
    vk::DescriptorSetAllocateInfo descSetAllocCI {
        .descriptorPool = m_descPool,
        .descriptorSetCount = slotCount,
        .pSetLayouts = layouts.data(),
    };
    m_descSets = dev.allocateDescriptorSets(descSetAllocCI);

    for (uint32_t i = 0; i < slotCount; ++i) {
        auto& slot = m_slots[i];
        slot.size = m_slotBytes;
        vk::BufferCreateInfo bufCI {
            .size = m_slotBytes,
            .usage = vk::BufferUsageFlagBits::eStorageBuffer,
            .sharingMode = vk::SharingMode::eExclusive,
        };
        slot.buffer = dev.createBuffer(bufCI);
        auto reqs = dev.getBufferMemoryRequirements(slot.buffer);
        uint32_t memType = findHostMemoryType(m_vkCtx, reqs.memoryTypeBits);
        if (memType == UINT32_MAX) {
            throw std::runtime_error("No host-visible memory type for NV12 readback buffer");
        }
        vk::MemoryAllocateInfo memCI {
            .allocationSize = reqs.size,
            .memoryTypeIndex = memType,
        };
        slot.memory = dev.allocateMemory(memCI);
        dev.bindBufferMemory(slot.buffer, slot.memory, 0);
        slot.mapped = dev.mapMemory(slot.memory, 0, VK_WHOLE_SIZE);

        slot.hostFrame = av_frame_alloc();
        if (!slot.hostFrame) {
            throw std::runtime_error("av_frame_alloc failed for host NV12 slot");
        }
        slot.hostFrame->format = AV_PIX_FMT_NV12;
        slot.hostFrame->width = int(m_width);
        slot.hostFrame->height = int(m_height);
        slot.hostFrame->data[0] = static_cast<uint8_t*>(slot.mapped);
        slot.hostFrame->linesize[0] = int(m_strideBytes);
        slot.hostFrame->data[1] = static_cast<uint8_t*>(slot.mapped) + m_uvOffsetBytes;
        slot.hostFrame->linesize[1] = int(m_strideBytes);

        vk::DescriptorImageInfo imgInfo {
            .sampler = m_sampler,
            .imageView = m_inputView,
            .imageLayout = vk::ImageLayout::eGeneral,
        };
        vk::DescriptorBufferInfo bufInfo {
            .buffer = slot.buffer,
            .offset = 0,
            .range = m_slotBytes,
        };
        vk::WriteDescriptorSet writes[2] = {
            {
                .dstSet = m_descSets[i],
                .dstBinding = 0,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                .pImageInfo = &imgInfo,
            },
            {
                .dstSet = m_descSets[i],
                .dstBinding = 1,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .pBufferInfo = &bufInfo,
            },
        };
        dev.updateDescriptorSets(2, writes, 0, nullptr);
        m_freeSlots.push_back(int(i));
    }
}

void alvr::EncodePipelineIntelVAAPI::destroyVulkan() {
    auto const& dev = m_vkCtx.dev;
    for (auto& slot : m_slots) {
        if (slot.hostFrame) {
            av_frame_free(&slot.hostFrame);
        }
        if (slot.mapped) {
            dev.unmapMemory(slot.memory);
            slot.mapped = nullptr;
        }
        if (slot.buffer) {
            dev.destroyBuffer(slot.buffer);
            slot.buffer = nullptr;
        }
        if (slot.memory) {
            dev.freeMemory(slot.memory);
            slot.memory = nullptr;
        }
    }
    m_slots.clear();

    if (m_descPool) {
        dev.destroyDescriptorPool(m_descPool);
        m_descPool = nullptr;
    }
    if (m_nv12Pipe) {
        dev.destroyPipeline(m_nv12Pipe);
        m_nv12Pipe = nullptr;
    }
    if (m_pipeLayout) {
        dev.destroyPipelineLayout(m_pipeLayout);
        m_pipeLayout = nullptr;
    }
    if (m_descLayout) {
        dev.destroyDescriptorSetLayout(m_descLayout);
        m_descLayout = nullptr;
    }
    if (m_shader) {
        dev.destroyShaderModule(m_shader);
        m_shader = nullptr;
    }
    if (m_inputView) {
        dev.destroyImageView(m_inputView);
        m_inputView = nullptr;
    }
    if (m_sampler) {
        dev.destroySampler(m_sampler);
        m_sampler = nullptr;
    }
    if (m_fence) {
        dev.destroyFence(m_fence);
        m_fence = nullptr;
    }
    if (m_cmdPool) {
        dev.destroyCommandPool(m_cmdPool);
        m_cmdPool = nullptr;
    }
}

void alvr::EncodePipelineIntelVAAPI::runNv12Pass(size_t slotIdx) {
    PushConstants pc {
        .width = m_width,
        .height = m_height,
        .strideWords = m_strideBytes / 4u,
        .yWords = (m_strideBytes / 4u) * m_height,
    };

    vk::CommandBufferBeginInfo beginInfo {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    m_cmdBuf.reset();
    m_cmdBuf.begin(beginInfo);

    vk::ImageMemoryBarrier imgBarrier {
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
        .dstAccessMask = vk::AccessFlagBits::eShaderRead,
        .oldLayout = vk::ImageLayout::eGeneral,
        .newLayout = vk::ImageLayout::eGeneral,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = m_inputImage,
        .subresourceRange = { vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1 },
    };
    m_cmdBuf.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eComputeShader,
        vk::DependencyFlags { },
        0,
        nullptr,
        0,
        nullptr,
        1,
        &imgBarrier
    );

    m_cmdBuf.bindPipeline(vk::PipelineBindPoint::eCompute, m_nv12Pipe);
    m_cmdBuf.pushConstants(m_pipeLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
    m_cmdBuf.bindDescriptorSets(
        vk::PipelineBindPoint::eCompute, m_pipeLayout, 0, m_descSets.at(slotIdx), { }
    );

    uint32_t groupsX = (m_strideBytes / 4u + 7u) / 8u;
    uint32_t groupsY = (m_height / 2u + 7u) / 8u;
    m_cmdBuf.dispatch(groupsX, groupsY, 1);

    vk::BufferMemoryBarrier bufBarrier {
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
        .dstAccessMask = vk::AccessFlagBits::eHostRead,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = m_slots[slotIdx].buffer,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    m_cmdBuf.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eHost,
        vk::DependencyFlags { },
        0,
        nullptr,
        1,
        &bufBarrier,
        0,
        nullptr
    );
    m_cmdBuf.end();

    vk::SubmitInfo submitInfo {
        .commandBufferCount = 1,
        .pCommandBuffers = &m_cmdBuf,
    };
    m_vkCtx.useQueue([&](vk::Queue& q) { q.submit(submitInfo, m_fence); });
    auto waitRes = m_vkCtx.dev.waitForFences(m_fence, true, UINT64_MAX);
    m_vkCtx.dev.resetFences(m_fence);
    if (waitRes != vk::Result::eSuccess) {
        throw std::runtime_error("NV12 readback fence wait failed");
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

void alvr::EncodePipelineIntelVAAPI::PushFrame(uint64_t targetTimestampNs, bool idr) {
    maybeLogStats();

    // Carry over any IDR that got dropped while slots were full.
    if (m_idrPending.exchange(false)) {
        idr = true;
    }

    int slotIdx = -1;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_exit || m_freeSlots.empty()) {
            if (idr) {
                m_idrPending.store(true);
            }
            m_lastPushDropped = true;
            m_backpressureDrops.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        slotIdx = m_freeSlots.back();
        m_freeSlots.pop_back();
    }

    auto const tNv0 = std::chrono::steady_clock::now();
    try {
        runNv12Pass(size_t(slotIdx));
    } catch (...) {
        if (idr) {
            m_idrPending.store(true);
        }
        std::lock_guard<std::mutex> lock(m_mutex);
        m_freeSlots.push_back(slotIdx);
        m_lastPushDropped = true;
        throw;
    }
    uint64_t const nv12UsSample = uint64_t(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - tNv0
        )
            .count()
    );
    m_statNv12Us.fetch_add(nv12UsSample, std::memory_order_relaxed);
    atomicMaxU64(m_maxNv12Us, nv12UsSample);

    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_jobs.push_back(Job { slotIdx, targetTimestampNs, idr });
        while (m_jobs.size() > m_queueDepth) {
            // Drop the oldest UNENCODED job (safe for P-frames), but never lose
            // its IDR request: preserve IDR on the next frame that encodes.
            if (m_jobs.front().idr) {
                m_idrPending.store(true);
            }
            m_freeSlots.push_back(m_jobs.front().slot);
            m_jobs.pop_front();
            m_queueDropsAtomic.fetch_add(1, std::memory_order_relaxed);
        }
        m_lastPushDropped = false;
        m_cv.notify_all();
    }
}

bool alvr::EncodePipelineIntelVAAPI::GetEncoded(FramePacket& packet) {
    uint32_t waitMs = m_lastPushDropped ? 0u : m_encodeWaitMs;
    std::unique_lock<std::mutex> lock(m_mutex);

    if (waitMs > 0) {
        m_cv.wait_for(lock, std::chrono::milliseconds(waitMs), [this] {
            return !m_outPackets.empty() || m_exit;
        });
    }
    if (m_outPackets.empty()) {
        if (m_exit) {
            throw std::runtime_error("Intel VAAPI encoder thread exited");
        }
        return false;
    }

    if (m_dropStalePackets && m_outPackets.size() > 1) {
        // Opt-in lowest-age mode: drop backed-up encoded packets to catch up,
        // at the cost of skipping P-frames (requires next IDR to clean up decode).
        // Default off (clean freeze): keep P-frame chain intact so the headset
        // holds its last good frame instead of rendering broken P-frames.
        uint64_t const skipped = m_outPackets.size() - 1;
        while (m_outPackets.size() > 1) {
            m_outPackets.pop_front();
        }
        m_staleOutDrops.fetch_add(skipped, std::memory_order_relaxed);
        m_idrPending.store(true);
    }

    auto out = std::move(m_outPackets.front());
    m_outPackets.pop_front();
    m_currentData = std::move(out.bytes);

    packet.data = m_currentData.data();
    packet.size = int(m_currentData.size());
    packet.pts = out.pts;
    packet.isIDR = out.idr;
    m_cv.notify_all();
    return true;
}

void alvr::EncodePipelineIntelVAAPI::SetParams(FfiDynamicEncoderParams params) {
    if (!params.updated || params.bitrate_bps <= 0) {
        return;
    }
    int64_t const openedBr = m_openedBitrate.load();
    m_requestedBitrate.store(int64_t(params.bitrate_bps));
    float fr = params.framerate > 0 ? params.framerate : float(m_refreshRate);
    m_requestedFramerateMilli.store(uint64_t(fr * 1000));

    // FFmpeg's VAAPI encoders pass VAEncMiscParameterTypeRateControl only as a
    // global init parameter: changing AVCodecContext::bit_rate after avcodec_open2
    // does NOT update Intel HW rate control. Warn once if target drifts far away.
    if (!m_bitrateWarned.load() && openedBr > 0
        && std::llabs(int64_t(params.bitrate_bps) - openedBr) > openedBr / 4) {
        m_bitrateWarned.store(true);
        Warn(
            "Intel QSV: target bitrate changed to %llu Mbps from %llu Mbps at open, but FFmpeg "
            "VAAPI ignores runtime bitrate changes. Set Video -> Bitrate mode to Constant for "
            "stable network latency.\n",
            (unsigned long long)(int64_t(params.bitrate_bps) / 1000000),
            (unsigned long long)(openedBr / 1000000)
        );
    }
}

std::string alvr::EncodePipelineIntelVAAPI::findIntelRenderNode() const { return pickIntelNode(); }

void alvr::EncodePipelineIntelVAAPI::threadMain() {
    try {
        initVa();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_initState = 1;
            m_cv.notify_all();
        }
        while (true) {
            Job job { -1, 0, false };
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_cv.wait(lock, [this] { return m_exit || !m_jobs.empty(); });
                if (m_exit) {
                    break;
                }
                job = m_jobs.front();
                m_jobs.pop_front();
            }

            // Note: runtime bitrate changes are intentionally not applied to
            // m_vaCtx after avcodec_open2 (FFmpeg VAAPI ignores them).

            maybeLogStats();

            auto const tUp0 = std::chrono::steady_clock::now();
            av_frame_unref(m_vaFrame);
            int err = av_hwframe_get_buffer(m_vaCtx->hw_frames_ctx, m_vaFrame, 0);
            if (err >= 0) {
                err = av_hwframe_transfer_data(m_vaFrame, m_slots[size_t(job.slot)].hostFrame, 0);
            }
            auto const tUp1 = std::chrono::steady_clock::now();

            // Sample NV12 luma bytes to confirm the GPU bridge wrote real pixels.
            {
                auto const* yp = static_cast<const uint8_t*>(m_slots[size_t(job.slot)].mapped);
                uint32_t const step = std::max<uint32_t>(1u, (m_strideBytes * m_height) / 256u);
                uint64_t sum = 0, cnt = 0;
                for (uint32_t off = 0; off < m_strideBytes * m_height; off += step) {
                    sum += yp[off];
                    cnt++;
                }
                m_statYsum.fetch_add(sum, std::memory_order_relaxed);
                m_statYcount.fetch_add(cnt, std::memory_order_relaxed);
            }

            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_freeSlots.push_back(job.slot);
                m_cv.notify_all();
            }

            if (err < 0) {
                m_statVaErrors.fetch_add(1, std::memory_order_relaxed);
            } else {
                m_vaFrame->pts = int64_t(job.pts);
                m_vaFrame->pict_type = job.idr ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
                if (job.idr) {
                    m_vaFrame->flags |= AV_FRAME_FLAG_KEY;
                } else {
                    m_vaFrame->flags &= ~AV_FRAME_FLAG_KEY;
                }

                err = avcodec_send_frame(m_vaCtx, m_vaFrame);
                if (err >= 0 || err == AVERROR(EAGAIN)) {
                    while (true) {
                        AVPacket* pkt = av_packet_alloc();
                        if (!pkt) {
                            m_statVaErrors.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                        int r = avcodec_receive_packet(m_vaCtx, pkt);
                        if (r < 0) {
                            av_packet_free(&pkt);
                            break;
                        }
                        OutPacket out;
                        out.bytes.assign(pkt->data, pkt->data + pkt->size);
                        out.pts = pkt->pts > 0 ? uint64_t(pkt->pts) : job.pts;
                        out.idr = (pkt->flags & AV_PKT_FLAG_KEY) != 0;
                        av_packet_free(&pkt);
                        if (!out.bytes.empty()) {
                            m_statPacketsOut.fetch_add(1, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lock(m_mutex);
                            m_outPackets.push_back(std::move(out));
                            m_cv.notify_all();
                        }
                    }
                } else {
                    m_statVaErrors.fetch_add(1, std::memory_order_relaxed);
                }
            }
            m_statJobsDone.fetch_add(1, std::memory_order_relaxed);
            uint64_t const upUsSample = uint64_t(
                std::chrono::duration_cast<std::chrono::microseconds>(tUp1 - tUp0).count()
            );
            m_statUploadUs.fetch_add(upUsSample, std::memory_order_relaxed);
            atomicMaxU64(m_maxUploadUs, upUsSample);
            auto const tEnc1 = std::chrono::steady_clock::now();
            uint64_t const encUsSample = uint64_t(
                std::chrono::duration_cast<std::chrono::microseconds>(tEnc1 - tUp1).count()
            );
            m_statEncodeUs.fetch_add(encUsSample, std::memory_order_relaxed);
            atomicMaxU64(m_maxEncodeUs, encUsSample);
        }
    } catch (std::exception const& e) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_initError = e.what();
            m_initState = 2;
            m_exit = true;
            m_cv.notify_all();
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_initError = "unknown exception";
        m_initState = 2;
        m_exit = true;
        m_cv.notify_all();
    }

    cleanupVa();
}

void alvr::EncodePipelineIntelVAAPI::initVa() {
    ensureFfmpegLogBridge();
    m_intelDevicePath = findIntelRenderNode();

    // Print node vendor + environment so a wrong node or LIBVA_DRIVER_NAME=nvidia
    // override is visible immediately.
    std::string nodeBase = std::filesystem::path(m_intelDevicePath).filename().string();
    std::string sysDir = "/sys/class/drm/" + nodeBase + "/device/";
    std::string vendor = "unknown";
    std::string kernelDriver = "unknown";
    {
        std::ifstream vf(sysDir + "vendor");
        if (vf.good()) {
            vf >> vendor;
        }
        std::error_code ec;
        auto drv = std::filesystem::read_symlink(sysDir + "driver", ec);
        if (!ec) {
            kernelDriver = drv.filename().string();
        }
    }
    const char* vaEnv = std::getenv("LIBVA_DRIVER_NAME");
    std::string vaEnvStr = vaEnv ? vaEnv : "(unset)";

    std::string driverName = "iHD";
    if (const char* envDriver = std::getenv("ALVR_INTEL_VAAPI_DRIVER"); envDriver != nullptr) {
        driverName = envDriver;
    }

    {
        char line[1024];
        std::snprintf(
            line,
            sizeof(line),
            "=== INTEL VAAPI OPEN node=%s vendor=%s kernel_driver=%s LIBVA_DRIVER_NAME_env=%s "
            "forcing_driver=%s ===",
            m_intelDevicePath.c_str(),
            vendor.c_str(),
            kernelDriver.c_str(),
            vaEnvStr.c_str(),
            driverName.c_str()
        );
        Warn("%s", line);
        alvr::appendBuildStampFile(line);
    }
    if (vendor != "0x8086") {
        Warn(
            "Intel QSV: node %s reports PCI vendor %s (expected Intel 0x8086)! Override with "
            "ALVR_INTEL_VAAPI_DEVICE.",
            m_intelDevicePath.c_str(),
            vendor.c_str()
        );
    }

    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "connection_type", "drm", 0);
    if (!driverName.empty() && driverName != "none") {
        av_dict_set(&opts, "driver", driverName.c_str(), 0);
    }

    int err = av_hwdevice_ctx_create(
        &m_vaDevice, AV_HWDEVICE_TYPE_VAAPI, m_intelDevicePath.c_str(), opts, 0
    );
    av_dict_free(&opts);
    if (err < 0) {
        throw std::runtime_error(
            "Failed to open Intel VAAPI device " + m_intelDevicePath + " (" + avErrorString(err)
            + " code=" + std::to_string(err) + "); see FFmpeg/libva lines above"
        );
    }

    {
        // Vendor string from initialized VAAPI display: proves which driver actually bound.
        AVVAAPIDeviceContext* vaDevCtx = reinterpret_cast<AVVAAPIDeviceContext*>(
            reinterpret_cast<AVHWDeviceContext*>(m_vaDevice->data)->hwctx
        );
        std::string vendorStr = "unknown";
        if (vaDevCtx && vaDevCtx->display) {
            const char* vs = vaQueryVendorString(vaDevCtx->display);
            if (vs) {
                vendorStr = vs;
            }
        }
        char line[1024];
        std::snprintf(
            line,
            sizeof(line),
            "=== INTEL VAAPI OPENED OK device=%s vendor_string=%s ===",
            m_intelDevicePath.c_str(),
            vendorStr.c_str()
        );
        Warn("%s", line);
        alvr::appendBuildStampFile(line);
    }

    m_vaFramesPool = av_hwframe_ctx_alloc(m_vaDevice);
    if (!m_vaFramesPool) {
        throw std::runtime_error("av_hwframe_ctx_alloc VAAPI failed");
    }
    auto* fctx = reinterpret_cast<AVHWFramesContext*>(m_vaFramesPool->data);
    fctx->format = AV_PIX_FMT_VAAPI;
    fctx->sw_format = AV_PIX_FMT_NV12;
    fctx->width = int(m_width);
    fctx->height = int(m_height);
    // Dynamic pool (0 = unlimited on-demand growth): FFmpeg's hw_base_encode
    // keeps input surfaces alive in the DPB as long as a frame is referenced
    // for P-frame prediction. A small fixed pool (e.g. 4) exhausts immediately,
    // failing av_hwframe_get_buffer with ENOMEM and starving the encoder.
    fctx->initial_pool_size = 0;
    err = av_hwframe_ctx_init(m_vaFramesPool);
    if (err < 0) {
        throw std::runtime_error("av_hwframe_ctx_init VAAPI failed");
    }

    const char* encoderName = m_codecId == ALVR_CODEC_HEVC ? "hevc_vaapi" : "h264_vaapi";
    const AVCodec* codec = avcodec_find_encoder_by_name(encoderName);
    if (!codec) {
        throw std::runtime_error(std::string("Encoder not built in FFmpeg: ") + encoderName);
    }
    const char* rcModeEnv = std::getenv("ALVR_INTEL_VAAPI_RC_MODE");
    std::string rcMode = (rcModeEnv != nullptr && *rcModeEnv != '\0') ? rcModeEnv : "CBR";
    int64_t br = m_requestedBitrate.load();
    m_openedBitrate.store(br);

    // Prefer Intel's fixed-function VDEnc low-power entrypoint (EncSliceLP): it
    // avoids VME pre-encode passes and typically cuts HW encode latency in half
    // on Alder Lake. Fall back to standard entrypoint automatically on failure.
    std::vector<bool> lpCandidates;
    if (m_lowPower) {
        lpCandidates.push_back(true);
    }
    lpCandidates.push_back(false);

    err = AVERROR_EXTERNAL;
    for (bool lp : lpCandidates) {
        m_vaCtx = avcodec_alloc_context3(codec);
        if (!m_vaCtx) {
            throw std::runtime_error("avcodec_alloc_context3 VAAPI failed");
        }

        m_vaCtx->width = int(m_width);
        m_vaCtx->height = int(m_height);
        m_vaCtx->pix_fmt = AV_PIX_FMT_VAAPI;
        m_vaCtx->sw_pix_fmt = AV_PIX_FMT_NV12;
        m_vaCtx->hw_frames_ctx = av_buffer_ref(m_vaFramesPool);
        m_vaCtx->time_base = AVRational { 1, 1000000000 };
        m_vaCtx->framerate = AVRational { m_refreshRate, 1 };
        m_vaCtx->max_b_frames = 0;
        m_vaCtx->gop_size = INT32_MAX / 2;
        m_vaCtx->color_range = AVCOL_RANGE_JPEG;
        m_vaCtx->colorspace = AVCOL_SPC_BT709;
        m_vaCtx->color_primaries = AVCOL_PRI_BT709;
        m_vaCtx->color_trc = AVCOL_TRC_IEC61966_2_1;
        m_vaCtx->flags |= AV_CODEC_FLAG_LOW_DELAY;

        if (m_codecId == ALVR_CODEC_H264) {
            m_vaCtx->profile = m_h264Profile;
            av_opt_set(
                m_vaCtx->priv_data, "coder", m_entropyCoding == ALVR_CAVLC ? "vlc" : "ac", 0
            );
        } else {
            m_vaCtx->profile = AV_PROFILE_HEVC_MAIN;
        }

        av_opt_set_int(m_vaCtx->priv_data, "compression_level", m_compressionLevel, 0);
        m_vaCtx->compression_level = m_compressionLevel;
        av_opt_set_int(m_vaCtx->priv_data, "low_power", lp ? 1 : 0, 0);

        av_opt_set(m_vaCtx->priv_data, "rc_mode", rcMode.c_str(), 0);
        av_opt_set_int(m_vaCtx->priv_data, "async_depth", m_asyncDepth, 0);
        if (rcMode == "CQP") {
            int qp = int(std::clamp(envInt("ALVR_INTEL_VAAPI_QP", 24), 1LL, 51LL));
            m_vaCtx->global_quality = qp;
            av_opt_set_int(m_vaCtx->priv_data, "qp", qp, 0);
        }
        m_vaCtx->refs = 1;

        m_vaCtx->bit_rate = br;
        m_vaCtx->rc_max_rate = br;
        // ~500 ms VBV buffer. A 1-frame VBV (br/framerate) starves Intel CBR rate
        // control and stalls throughput; ~500 ms still bounds latency bursts.
        m_vaCtx->rc_buffer_size = br / 2;

        err = avcodec_open2(m_vaCtx, codec, nullptr);
        if (err >= 0) {
            m_lowPowerActive = lp;
            break;
        }
        Warn(
            "Intel VAAPI: avcodec_open2 failed with low_power=%d: %s (%d)%s\n",
            lp ? 1 : 0,
            avErrorString(err).c_str(),
            err,
            lp ? " - retrying standard VME entrypoint" : ""
        );
        alvr::appendBuildStampFile("Intel VAAPI low_power open2 failed, trying next candidate");
        avcodec_free_context(&m_vaCtx);
    }
    if (!m_vaCtx) {
        throw alvr::AvException("Intel VAAPI avcodec_open2 failed:", err);
    }

    {
        char cfgLine[512];
        std::snprintf(
            cfgLine,
            sizeof(cfgLine),
            "=== INTEL QSV CONFIG compression_level=%d async_depth=%d rc_mode=%s low_power=%d ===",
            m_compressionLevel,
            m_asyncDepth,
            rcMode.c_str(),
            m_lowPowerActive ? 1 : 0
        );
        Warn("%s", cfgLine);
        alvr::appendBuildStampFile(cfgLine);
    }

    m_vaFrame = av_frame_alloc();
    if (!m_vaFrame) {
        throw std::runtime_error("av_frame_alloc VAAPI failed");
    }

    char line[1024];
    std::snprintf(
        line,
        sizeof(line),
        "=== INTEL QUICK SYNC ACTIVE codec=%s %ux%u device=%s low_power=%d ===",
        m_codecId == ALVR_CODEC_HEVC ? "HEVC" : "H264",
        m_width,
        m_height,
        m_intelDevicePath.c_str(),
        m_lowPowerActive ? 1 : 0
    );
    Warn("%s", line);
    alvr::appendBuildStampFile(line);
}

void alvr::EncodePipelineIntelVAAPI::maybeLogStats() {
    std::lock_guard<std::mutex> guard(m_statsLogMutex);
    auto const now = std::chrono::steady_clock::now();
    double elapsedS = m_lastStatsLog.time_since_epoch().count() == 0
        ? 5.0
        : std::chrono::duration<double>(now - m_lastStatsLog).count();
    if (m_lastStatsLog.time_since_epoch().count() != 0 && elapsedS < 5.0) {
        return;
    }
    m_lastStatsLog = now;

    uint64_t const jobs = m_statJobsDone.exchange(0, std::memory_order_relaxed);
    uint64_t const pkts = m_statPacketsOut.exchange(0, std::memory_order_relaxed);
    uint64_t const nv12Us = m_statNv12Us.exchange(0, std::memory_order_relaxed);
    uint64_t const uploadUs = m_statUploadUs.exchange(0, std::memory_order_relaxed);
    uint64_t const encUs = m_statEncodeUs.exchange(0, std::memory_order_relaxed);
    uint64_t const errs = m_statVaErrors.exchange(0, std::memory_order_relaxed);
    uint64_t const slotStarved = m_backpressureDrops.exchange(0, std::memory_order_relaxed);
    uint64_t const queueDrops = m_queueDropsAtomic.exchange(0, std::memory_order_relaxed);
    uint64_t const staleOut = m_staleOutDrops.exchange(0, std::memory_order_relaxed);
    uint64_t const ysum = m_statYsum.exchange(0, std::memory_order_relaxed);
    uint64_t const ycnt = m_statYcount.exchange(0, std::memory_order_relaxed);
    uint64_t const nv12MaxUs = m_maxNv12Us.exchange(0, std::memory_order_relaxed);
    uint64_t const upMaxUs = m_maxUploadUs.exchange(0, std::memory_order_relaxed);
    uint64_t const encMaxUs = m_maxEncodeUs.exchange(0, std::memory_order_relaxed);

    if (jobs == 0 && pkts == 0 && slotStarved == 0 && queueDrops == 0 && staleOut == 0) {
        return;
    }

    double const fps = double(jobs) / std::max(0.001, elapsedS);
    double const pktFps = double(pkts) / std::max(0.001, elapsedS);
    double const nv12Ms = jobs ? (double(nv12Us) / double(jobs)) / 1000.0 : 0.0;
    double const upMs = jobs ? (double(uploadUs) / double(jobs)) / 1000.0 : 0.0;
    double const encMs = jobs ? (double(encUs) / double(jobs)) / 1000.0 : 0.0;
    double const yMean = ycnt ? double(ysum) / double(ycnt) : -1.0;

    char line[1024];
    std::snprintf(
        line,
        sizeof(line),
        "=== INTEL QSV STATS thread_fps=%.1f packet_fps=%.1f nv12_ms=%.2f upload_ms=%.2f "
        "encode_ms=%.2f max_nv12_ms=%.2f max_up_ms=%.2f max_enc_ms=%.2f "
        "drops_slot_starved=%llu drops_queue_unencoded=%llu "
        "drops_stale_packet=%llu errors=%llu y_mean=%.1f ===",
        fps,
        pktFps,
        nv12Ms,
        upMs,
        encMs,
        double(nv12MaxUs) / 1000.0,
        double(upMaxUs) / 1000.0,
        double(encMaxUs) / 1000.0,
        (unsigned long long)slotStarved,
        (unsigned long long)queueDrops,
        (unsigned long long)staleOut,
        (unsigned long long)errs,
        yMean
    );
    Warn("%s", line);
    alvr::appendBuildStampFile(line);
}

void alvr::EncodePipelineIntelVAAPI::cleanupVa() {
    if (m_vaFrame) {
        av_frame_free(&m_vaFrame);
    }
    if (m_vaCtx) {
        avcodec_free_context(&m_vaCtx);
    }
    if (m_vaFramesPool) {
        av_buffer_unref(&m_vaFramesPool);
    }
    if (m_vaDevice) {
        av_buffer_unref(&m_vaDevice);
    }
}
