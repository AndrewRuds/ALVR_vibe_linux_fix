#pragma once

#include "EncodePipeline.h"
#include "Renderer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" struct AVBufferRef;
extern "C" struct AVCodecContext;
extern "C" struct AVFrame;

namespace alvr {

// Encodes on Intel Quick Sync (VAAPI) while ALVR renders/composes on NVIDIA.
//
// Final RGBA output on NVIDIA is converted to NV12 by a compute shader directly
// into a host-visible VkBuffer (no CUDA context, no NVENC surfaces, minimal
// PCIe bytes). A dedicated encoder thread uploads those host NV12 frames into
// VAAPI surfaces and encodes with h264_vaapi/hevc_vaapi on the Intel render node.
class EncodePipelineIntelVAAPI : public EncodePipeline {
public:
    EncodePipelineIntelVAAPI(
        VkContext& nvidiaCtx, const render::Output& output, uint32_t width, uint32_t height
    );
    ~EncodePipelineIntelVAAPI() override;

    void PushFrame(uint64_t targetTimestampNs, bool idr) override;
    bool GetEncoded(FramePacket& packet) override;
    void SetParams(FfiDynamicEncoderParams params) override;
    int GetCodec() override { return m_codecId; }

    const std::string& devicePath() const { return m_intelDevicePath; }

private:
    struct Slot {
        vk::Buffer buffer;
        vk::DeviceMemory memory;
        void* mapped = nullptr;
        VkDeviceSize size = 0;
        AVFrame* hostFrame = nullptr; // non-owning data pointers into mapped
    };

    struct Job {
        int slot;
        uint64_t pts;
        bool idr;
    };

    struct OutPacket {
        std::vector<uint8_t> bytes;
        uint64_t pts;
        bool idr;
    };

    struct PushConstants {
        uint32_t width;
        uint32_t height;
        uint32_t strideWords;
        uint32_t yWords;
    };

    VkContext& m_vkCtx;
    vk::Image m_inputImage;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_strideBytes = 0; // Y row stride (also UV row stride), multiple of 4
    uint32_t m_uvOffsetBytes = 0;
    VkDeviceSize m_slotBytes = 0;

    int m_codecId = 0;
    int m_entropyCoding = 1;
    int m_h264Profile = 0;
    int m_refreshRate = 90;
    uint32_t m_queueDepth = 1;
    uint32_t m_encodeWaitMs = 12;
    int m_compressionLevel = 7;
    int m_asyncDepth = 1;
    bool m_lowPower = true;
    bool m_lowPowerActive = false;
    bool m_dropStalePackets = false;
    std::atomic<bool> m_idrPending { false };
    std::atomic<uint64_t> m_staleOutDrops { 0 };

    // Atomic stats counters for 5-second telemetry line.
    std::atomic<uint64_t> m_statJobsDone { 0 };
    std::atomic<uint64_t> m_statPacketsOut { 0 };
    std::atomic<uint64_t> m_statNv12Us { 0 };
    std::atomic<uint64_t> m_statUploadUs { 0 };
    std::atomic<uint64_t> m_statEncodeUs { 0 };
    std::atomic<uint64_t> m_maxNv12Us { 0 };
    std::atomic<uint64_t> m_maxUploadUs { 0 };
    std::atomic<uint64_t> m_maxEncodeUs { 0 };
    std::atomic<uint64_t> m_statVaErrors { 0 };
    std::atomic<uint64_t> m_statYsum { 0 };
    std::atomic<uint64_t> m_statYcount { 0 };
    std::atomic<uint64_t> m_queueDropsAtomic { 0 };
    std::atomic<uint64_t> m_backpressureDrops { 0 };
    std::mutex m_statsLogMutex;
    std::chrono::steady_clock::time_point m_lastStatsLog { };
    void maybeLogStats();

    // Vulkan NV12 conversion on NVIDIA, touched only on the caller thread.
    vk::CommandPool m_cmdPool;
    vk::CommandBuffer m_cmdBuf;
    vk::Fence m_fence;
    vk::Sampler m_sampler;
    vk::ImageView m_inputView;
    vk::ShaderModule m_shader;
    vk::DescriptorSetLayout m_descLayout;
    vk::PipelineLayout m_pipeLayout;
    vk::Pipeline m_nv12Pipe;
    vk::DescriptorPool m_descPool;
    std::vector<Slot> m_slots;
    std::vector<vk::DescriptorSet> m_descSets;

    // Shared between caller thread and encode thread.
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<int> m_freeSlots;
    std::deque<Job> m_jobs;
    std::deque<OutPacket> m_outPackets;
    bool m_exit = false;
    bool m_threadStarted = false;
    bool m_lastPushDropped = false;

    std::thread m_thread;
    int m_initState = 0; // 0 = initializing, 1 = ready, 2 = failed
    std::string m_initError;
    std::string m_intelDevicePath;

    // Only used on encode thread (after join they are already freed).
    AVBufferRef* m_vaDevice = nullptr;
    AVBufferRef* m_vaFramesPool = nullptr;
    AVCodecContext* m_vaCtx = nullptr;
    AVFrame* m_vaFrame = nullptr;
    std::vector<uint8_t> m_currentData;

    std::atomic<int64_t> m_requestedBitrate { 0 };
    std::atomic<int64_t> m_openedBitrate { 0 };
    std::atomic<uint64_t> m_requestedFramerateMilli { 90000 };
    std::atomic<bool> m_bitrateWarned { false };

    void initVulkan(const render::Output& output);
    void destroyVulkan();
    void runNv12Pass(size_t slotIdx);
    void threadMain();
    void initVa();
    void cleanupVa();
    std::string findIntelRenderNode() const;
};

}
