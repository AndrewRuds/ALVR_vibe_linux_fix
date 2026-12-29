#include "Renderer.hpp"

#include "alvr_server/bindings.h"

#include <algorithm>
#include <chrono>
#include <optional>
#include <unistd.h>
#include <vulkan/vulkan_structs.hpp>

namespace alvr::render::detail {

RenderPipeline::RenderPipeline(
    VkContext const& ctx, vk::DescriptorSetLayout& layout, PipelineCreateInfo& pipelineCI
) {
    vk::ShaderModuleCreateInfo shaderCI {
        .codeSize = pipelineCI.shaderData.size(),
        .pCode = reinterpret_cast<u32 const*>(pipelineCI.shaderData.data()),
    };
    shader = ctx.dev.createShaderModule(shaderCI);

    // Every pass shares one push-constant range; shaders that do not declare
    // the block simply ignore it.
    vk::PushConstantRange pushRange {
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(PushConstants),
    };
    vk::PipelineLayoutCreateInfo pipeLayoutCI {
        .setLayoutCount = 1,
        .pSetLayouts = &layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushRange,
    };
    pipeLayout = ctx.dev.createPipelineLayout(pipeLayoutCI);

    vk::SpecializationInfo specInfo {
        .mapEntryCount = static_cast<u32>(pipelineCI.specs.size()),
        .pMapEntries = pipelineCI.specs.data(),
        .dataSize = pipelineCI.specData.size(),
        .pData = pipelineCI.specData.data(),
    };

    vk::PipelineShaderStageCreateInfo stageCI {
        .stage = vk::ShaderStageFlagBits::eCompute,
        .module = shader,
        .pName = "main",
        .pSpecializationInfo = not pipelineCI.specs.empty() ? &specInfo : nullptr,
    };
    vk::ComputePipelineCreateInfo pipeCI {
        .stage = stageCI,
        .layout = pipeLayout,
    };
    auto [result, pipes] = ctx.dev.createComputePipelines({}, pipeCI);

    assert(result == vk::Result::eSuccess);
    pipe = pipes[0];
};

void RenderPipeline::render(
    VkContext const& ctx,
    vk::CommandBuffer cmdBuf,
    vk::ImageView in,
    vk::ImageView out,
    vk::Extent2D outSize,
    PushConstants const& pushConstants
) {
    cmdBuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe);
    cmdBuf.pushConstants(
        pipeLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushConstants), &pushConstants
    );

    vk::DescriptorImageInfo descImgInfoIn {
        .imageView = in,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
    };
    vk::DescriptorImageInfo descImgInfoOut {
        .imageView = out,
        .imageLayout = vk::ImageLayout::eGeneral,
    };

    vk::WriteDescriptorSet descWriteSets[2];
    descWriteSets[0] = {
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eCombinedImageSampler,
        .pImageInfo = &descImgInfoIn,
    };
    descWriteSets[1] = {
        .dstBinding = 1,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eStorageImage,
        .pImageInfo = &descImgInfoOut,
    };
    cmdBuf.pushDescriptorSetKHR(
        vk::PipelineBindPoint::eCompute, pipeLayout, 0, descWriteSets, ctx.dispatch
    );

    cmdBuf.dispatch((outSize.width + 7) / 8, (outSize.height + 7) / 8, 1);
}

void RenderPipeline::destroy(VkContext const& ctx) {
    ctx.dev.destroy(pipe);
    ctx.dev.destroy(pipeLayout);
    ctx.dev.destroy(shader);
}

}

#ifndef DRM_FORMAT_INVALID
#define DRM_FORMAT_INVALID 0
#define fourcc_code(a, b, c, d)                                                                    \
    ((uint32_t)(a) | ((uint32_t)(b) << 8) | ((uint32_t)(c) << 16) | ((uint32_t)(d) << 24))
#define DRM_FORMAT_ARGB8888 fourcc_code('A', 'R', '2', '4')
#define DRM_FORMAT_ABGR8888 fourcc_code('A', 'B', '2', '4')
#define fourcc_mod_code(vendor, val) ((((uint64_t)vendor) << 56) | ((val) & 0x00ffffffffffffffULL))
#define DRM_FORMAT_MOD_INVALID fourcc_mod_code(0, ((1ULL << 56) - 1))
#define DRM_FORMAT_MOD_LINEAR fourcc_mod_code(0, 0)
#define DRM_FORMAT_MOD_VENDOR_AMD 0x02
#define AMD_FMT_MOD_DCC_SHIFT 13
#define AMD_FMT_MOD_DCC_MASK 0x1
#define IS_AMD_FMT_MOD(val) (((val) >> 56) == DRM_FORMAT_MOD_VENDOR_AMD)
#define AMD_FMT_MOD_GET(field, value)                                                              \
    (((value) >> AMD_FMT_MOD_##field##_SHIFT) & AMD_FMT_MOD_##field##_MASK)
#endif

static bool filter_modifier(uint64_t modifier) {
    if (IS_AMD_FMT_MOD(modifier)) {
        // DCC not supported as encode input
        if (AMD_FMT_MOD_GET(DCC, modifier)) {
            return false;
        }
    }
    return true;
}

static u32 to_drm_format(vk::Format format) {
    switch (format) {
    case vk::Format::eB8G8R8A8Unorm:
        return DRM_FORMAT_ARGB8888;
    case vk::Format::eR8G8B8A8Unorm:
        return DRM_FORMAT_ABGR8888;
    default:
        // assert(false);
        return DRM_FORMAT_INVALID;
    }
}

using namespace alvr;
using namespace alvr::render;

u32 memoryTypeIndex(VkContext const& ctx, vk::MemoryPropertyFlags properties, u32 typeBits) {
    auto prop = ctx.physDev.getMemoryProperties();
    for (u32 i = 0; i < prop.memoryTypeCount; ++i) {
        if ((prop.memoryTypes[i].propertyFlags & properties) == properties && typeBits & (1 << i)) {
            return i;
        }
    }
    throw std::runtime_error("No matching memoryTypeIndex found");
}

// Create or import Image, depending on whether an fd is passed. viewFormat
// overrides the view's format; the image must be MUTABLE_FORMAT for that to
// be legal when it differs from imageCI.format.
inline Image createImage(
    VkContext const& ctx,
    vk::ImageCreateInfo imageCI,
    std::optional<int> fd = std::nullopt,
    std::optional<vk::Format> viewFormat = std::nullopt
) {
    vk::ExternalMemoryImageCreateInfo extMemImgCI {
        .handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd,
    };
    if (fd.has_value()) {
        extMemImgCI.pNext = imageCI.pNext;
        imageCI.pNext = &extMemImgCI;
    }

    Image img {
        .image = ctx.dev.createImage(imageCI),
        .layout = imageCI.initialLayout,
    };

    vk::MemoryDedicatedRequirements dedicatedReqs {};
    vk::MemoryRequirements2 memReqs {
        .pNext = &dedicatedReqs,
    };
    vk::ImageMemoryRequirementsInfo2 memReqInfo {
        .image = img.image,
    };
    ctx.dev.getImageMemoryRequirements2(&memReqInfo, &memReqs);

    vk::ImportMemoryFdInfoKHR importMemInfo {
        .handleType = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd,
        .fd = fd.value_or(-1),
    };
    vk::MemoryDedicatedAllocateInfo memDedicatedInfo {
        .pNext = fd.has_value() ? &importMemInfo : nullptr,
        .image = img.image,
    };
    vk::MemoryAllocateInfo memAllocInfo {
        .pNext = &memDedicatedInfo,
        .allocationSize = memReqs.memoryRequirements.size,
        .memoryTypeIndex = memoryTypeIndex(
            ctx, vk::MemoryPropertyFlagBits::eDeviceLocal, memReqs.memoryRequirements.memoryTypeBits
        ),
    };
    img.memory = ctx.dev.allocateMemory(memAllocInfo);

    vk::BindImageMemoryInfo bindImgInfo {
        .image = img.image,
        .memory = img.memory,
        .memoryOffset = 0,
    };
    ctx.dev.bindImageMemory2(bindImgInfo);

    vk::ImageViewCreateInfo imgViewCI {
        .image = img.image,
        .viewType = vk::ImageViewType::e2D,
        .format = viewFormat.value_or(imageCI.format),
        .components {
            .r = vk::ComponentSwizzle::eIdentity,
            .g = vk::ComponentSwizzle::eIdentity,
            .b = vk::ComponentSwizzle::eIdentity,
            .a = vk::ComponentSwizzle::eIdentity,
        },
        .subresourceRange {
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .baseMipLevel = 0,
            .levelCount = imageCI.mipLevels,
            .baseArrayLayer = 0,
            .layerCount = imageCI.arrayLayers,
        },
    };
    img.view = ctx.dev.createImageView(imgViewCI);

    return img;
}

Output createOutputImage(
    VkContext const& ctx, vk::Extent2D extent, vk::Format format, HandleType handleType
) {
    Image img;
    Output out;

    vk::ImageCreateInfo imgCI {
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {
            .width = extent.width,
            .height = extent.height,
            .depth = 1,
        },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        // TransferSrc lets the software encoder copy it to host memory.
        .usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled
            | vk::ImageUsageFlagBits::eTransferSrc,
        .sharingMode = vk::SharingMode::eExclusive,
        .initialLayout = vk::ImageLayout::eUndefined,
    };

    img.layout = imgCI.initialLayout;

    vk::ExternalMemoryImageCreateInfo extImgCI {};

    // Lifetime
    std::vector<uint64_t> imageModifiers;

    // TODO: Actually import this
    bool haveDmaBuf = true;
    bool haveDrmModifiers = true;
    std::vector<vk::DrmFormatModifierPropertiesEXT> modProps;

    if (haveDrmModifiers && handleType == HandleType::DmaBuf) {
        imgCI.tiling = vk::ImageTiling::eDrmFormatModifierEXT;

        vk::DrmFormatModifierPropertiesListEXT modPropList {};
        vk::FormatProperties2 formatProps {
            .pNext = &modPropList,
        };
        ctx.physDev.getFormatProperties2(imgCI.format, &formatProps);

        modProps.resize(modPropList.drmFormatModifierCount);
        modPropList.pDrmFormatModifierProperties = modProps.data();
        ctx.physDev.getFormatProperties2(imgCI.format, &formatProps);

        for (auto& prop : modProps) {
            if (!filter_modifier(prop.drmFormatModifier)) {
                continue;
            }

            vk::PhysicalDeviceImageDrmFormatModifierInfoEXT modInfo {
                .drmFormatModifier = prop.drmFormatModifier,
                .sharingMode = imgCI.sharingMode,
                .queueFamilyIndexCount = imgCI.queueFamilyIndexCount,
                .pQueueFamilyIndices = imgCI.pQueueFamilyIndices,
            };
            vk::PhysicalDeviceImageFormatInfo2 formatInfo {
                .pNext = &modInfo,
                .format = imgCI.format,
                .type = imgCI.imageType,
                .tiling = imgCI.tiling,
                .usage = imgCI.usage,
                .flags = imgCI.flags,
            };
            vk::ImageFormatProperties2 imgFormatProps {
                .pNext = nullptr,
            };
            auto result = ctx.physDev.getImageFormatProperties2(&formatInfo, &imgFormatProps);
            if (result == vk::Result::eSuccess)
                imageModifiers.push_back(prop.drmFormatModifier);
        }

        extImgCI.handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT;

        vk::ImageDrmFormatModifierListCreateInfoEXT modListCI {
            .pNext = &extImgCI,
            .drmFormatModifierCount = static_cast<u32>(imageModifiers.size()),
            .pDrmFormatModifiers = imageModifiers.data(),
        };

        imgCI.pNext = &modListCI;

        img.image = ctx.dev.createImage(imgCI);
    } else if (haveDmaBuf && handleType == HandleType::DmaBuf) {
        extImgCI.handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT;
        imgCI.pNext = &extImgCI;
        imgCI.tiling = vk::ImageTiling::eLinear;

        img.image = ctx.dev.createImage(imgCI);
    } else if (handleType == HandleType::OpaqueFd) {
        extImgCI.handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd;
        imgCI.pNext = &extImgCI;
        imgCI.tiling = vk::ImageTiling::eOptimal;

        img.image = ctx.dev.createImage(imgCI);
    } else if (handleType == HandleType::None) {
        imgCI.tiling = vk::ImageTiling::eOptimal;

        img.image = ctx.dev.createImage(imgCI);
    }

    vk::MemoryDedicatedRequirements dedicatedReqs {};
    vk::MemoryRequirements2 memReqs {
        .pNext = &dedicatedReqs,
    };

    vk::ImageMemoryRequirementsInfo2 memReqInfo {
        .image = img.image,
    };
    ctx.dev.getImageMemoryRequirements2(&memReqInfo, &memReqs);

    vk::MemoryDedicatedAllocateInfo memDedicatedInfo {
        .image = img.image,
    };
    vk::ExportMemoryAllocateInfo memExportInfo {
        .handleTypes = extImgCI.handleTypes,
    };
    if (handleType != HandleType::None)
        memDedicatedInfo.pNext = &memExportInfo;

    vk::MemoryAllocateInfo memAllocInfo {
        .pNext = &memDedicatedInfo,
        .allocationSize = memReqs.memoryRequirements.size,
        .memoryTypeIndex = memoryTypeIndex(
            ctx, vk::MemoryPropertyFlagBits::eDeviceLocal, memReqs.memoryRequirements.memoryTypeBits
        ),
    };
    img.memory = ctx.dev.allocateMemory(memAllocInfo);

    vk::BindImageMemoryInfo bindImgInfo {
        .image = img.image,
        .memory = img.memory,
        .memoryOffset = 0,
    };
    ctx.dev.bindImageMemory2(bindImgInfo);

    // Only the dma-buf export produces a DRM descriptor; the opaque-fd path
    // leaves out.drm zeroed.
    if (handleType == HandleType::DmaBuf) {
        vk::MemoryGetFdInfoKHR memFdInfo {
            .memory = img.memory,
            .handleType = vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT,
        };
        out.drm.fd = ctx.dev.getMemoryFdKHR(memFdInfo, ctx.dispatch);

        if (haveDrmModifiers) {
            auto imgDrmProps
                = ctx.dev.getImageDrmFormatModifierPropertiesEXT(img.image, ctx.dispatch);

            out.drm.modifier = imgDrmProps.drmFormatModifier;
            for (auto prop : modProps) {
                if (prop.drmFormatModifier == out.drm.modifier)
                    out.drm.planes = prop.drmFormatModifierPlaneCount;
            }
        } else {
            out.drm.modifier = DRM_FORMAT_MOD_INVALID;
            out.drm.planes = 1;
        }

        for (u32 i = 0; i < out.drm.planes; ++i) {
            vk::ImageSubresource subresource {
                .aspectMask = static_cast<vk::ImageAspectFlags>(
                    haveDrmModifiers ? VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT << i
                                     : VK_IMAGE_ASPECT_COLOR_BIT
                ),
            };
            auto layout = ctx.dev.getImageSubresourceLayout(img.image, subresource);
            out.drm.strides[i] = layout.rowPitch;
            out.drm.offsets[i] = layout.offset;
        }

        out.drm.format = to_drm_format(imgCI.format);
    }

    vk::ImageViewCreateInfo imgViewCI {
        .image = img.image,
        .viewType = vk::ImageViewType::e2D,
        .format = imgCI.format,
        .components {
            .r = vk::ComponentSwizzle::eIdentity,
            .g = vk::ComponentSwizzle::eIdentity,
            .b = vk::ComponentSwizzle::eIdentity,
            .a = vk::ComponentSwizzle::eIdentity,
        },
        .subresourceRange {
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .baseMipLevel = 0,
            .levelCount = imgCI.mipLevels,
            .baseArrayLayer = 0,
            .layerCount = imgCI.arrayLayers,
        },
    };
    img.view = ctx.dev.createImageView(imgViewCI);

    // out.semaphore = ctx.dev.createSemaphore({});

    out.imageCI = imgCI;
    out.size = memReqs.memoryRequirements.size;
    out.image = img;

    return out;
}

// The import must match how SteamVR created the image: its real format
// and MUTABLE_FORMAT (passed in CreateSwapTextureSet), and no format list
// since SteamVR's image has none. A list could let the driver choose a
// different memory layout (e.g. compression) than the exporter did.
// MUTABLE_FORMAT is what makes the UNORM view of an sRGB image legal.
static vk::ImageCreateInfo makeImportImageCI(vk::Format format, vk::Extent2D extent) {
    // TODO: Only put the usage flags for the images that need to have them
    return vk::ImageCreateInfo {
        .flags = vk::ImageCreateFlagBits::eMutableFormat,
        .imageType = vk::ImageType::e2D,
        .format = format,

        .extent = {
            .width = extent.width,
            .height = extent.height,
            .depth = 1,
        },

        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .usage = vk::ImageUsageFlagBits::eTransferSrc
            | vk::ImageUsageFlagBits::eInputAttachment | vk::ImageUsageFlagBits::eSampled,
        .sharingMode = vk::SharingMode::eExclusive,
        .initialLayout = vk::ImageLayout::eUndefined,
    };
}

static vk::ImageCreateInfo makeInputImageCI(RendererCreateInfo const& createInfo) {
    return makeImportImageCI(createInfo.format, createInfo.inputEyeExtent);
}

namespace alvr::render {

bool canImportInputImages(VkContext const& ctx, RendererCreateInfo const& createInfo) {
    vk::ImageCreateInfo imageCI = makeInputImageCI(createInfo);
    vk::ExternalMemoryImageCreateInfo extMemImgCI {
        .handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd,
    };
    imageCI.pNext = &extMemImgCI;

    vk::Image image;
    try {
        image = ctx.dev.createImage(imageCI);
    } catch (std::exception const& e) {
        Info("Texture import probe: cannot create image: %s\n", e.what());
        return false;
    }

    bool ok = false;
    // Probe with a dup so the caller's fd stays usable for the real import.
    int fd = dup(createInfo.inputImgFds[0]);
    if (fd >= 0) {
        try {
            vk::MemoryRequirements2 memReqs {};
            vk::ImageMemoryRequirementsInfo2 memReqInfo { .image = image };
            ctx.dev.getImageMemoryRequirements2(&memReqInfo, &memReqs);

            vk::ImportMemoryFdInfoKHR importMemInfo {
                .handleType = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd,
                .fd = fd,
            };
            vk::MemoryDedicatedAllocateInfo memDedicatedInfo {
                .pNext = &importMemInfo,
                .image = image,
            };
            vk::MemoryAllocateInfo memAllocInfo {
                .pNext = &memDedicatedInfo,
                .allocationSize = memReqs.memoryRequirements.size,
                .memoryTypeIndex = memoryTypeIndex(
                    ctx,
                    vk::MemoryPropertyFlagBits::eDeviceLocal,
                    memReqs.memoryRequirements.memoryTypeBits
                ),
            };
            // On success Vulkan owns the fd and freeing the memory closes it.
            auto memory = ctx.dev.allocateMemory(memAllocInfo);
            ok = true;
            ctx.dev.free(memory);
        } catch (std::exception const& e) {
            // A failed import leaves the fd with us.
            close(fd);
            Info("Texture import probe: import failed: %s\n", e.what());
        }
    }

    ctx.dev.destroy(image);
    return ok;
}

Renderer::Renderer(
    VkContext const& vkCtx, RendererCreateInfo& createInfo, std::vector<PipelineCreateInfo> pipeCIs
) {
    outExtent = createInfo.outputExtent;
    m_stagingCount = static_cast<u32>(std::min<size_t>(pipeCIs.size(), StagingImgCount));
    m_pipeFullOut.clear();
    m_pipeDynamicDims.clear();
    for (auto const& ci : pipeCIs) {
        m_pipeFullOut.push_back(ci.fullOutIntermediate);
        m_pipeDynamicDims.push_back(ci.usesDynamicDims);
    }

    createInputs(vkCtx, createInfo);

    // VAAPI imports through DRM-PRIME and wants a dma-buf; NvEnc imports
    // through CUDA interop and wants an opaque fd. The software encoder,
    // used on other GPUs, only copies it to host memory and needs no export.
    output = createOutputImage(
        vkCtx,
        createInfo.outputExtent,
        unormFormatOf(createInfo.format),
        vkCtx.meta.vendor == Vendor::Nvidia      ? HandleType::OpaqueFd
            : vkCtx.meta.vendor == Vendor::Other ? HandleType::None
                                                 : HandleType::DmaBuf
    );

    vk::QueryPoolCreateInfo poolCI {
        .queryType = vk::QueryType::eTimestamp,
        .queryCount = 2,
    };
    timestampPool = vkCtx.dev.createQueryPool(poolCI);

    vk::CommandPoolCreateInfo cmdPoolCI {
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = vkCtx.meta.queueFamily,
    };
    cmdPool = vkCtx.dev.createCommandPool(cmdPoolCI);

    vk::CommandBufferAllocateInfo cmdBufAllocInfo {
        .commandPool = cmdPool,
        .level = vk::CommandBufferLevel::ePrimary,
        .commandBufferCount = 1,
    };
    cmdBuf = vkCtx.dev.allocateCommandBuffers(cmdBufAllocInfo)[0];

    vk::SamplerCreateInfo samplerCI {
        .magFilter = vk::Filter::eLinear,
        .minFilter = vk::Filter::eLinear,
        .mipmapMode = vk::SamplerMipmapMode::eLinear,
        .addressModeU = vk::SamplerAddressMode::eRepeat,
        .addressModeV = vk::SamplerAddressMode::eRepeat,
        .addressModeW = vk::SamplerAddressMode::eRepeat,

        .anisotropyEnable = vkCtx.meta.samplerAnisotropy,
        .maxAnisotropy = std::min(16.f, vkCtx.meta.maxSamplerAnisotropy),

        .borderColor = vk::BorderColor::eFloatTransparentBlack,
    };
    sampler = vkCtx.dev.createSampler(samplerCI);

    vk::DescriptorSetLayoutBinding descBindings[2];
    descBindings[0] = {
        .binding = 0,
        .descriptorType = vk::DescriptorType::eCombinedImageSampler,
        .descriptorCount = 1,
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .pImmutableSamplers = &sampler,
    };
    descBindings[1] = {
        .binding = 1,
        .descriptorType = vk::DescriptorType::eStorageImage,
        .descriptorCount = 1,
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
    };

    vk::DescriptorSetLayoutCreateInfo descLayoutCI {
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = 2,
        .pBindings = descBindings,
    };
    descLayout = vkCtx.dev.createDescriptorSetLayout(descLayoutCI);

    pipes.reserve(pipeCIs.size());
    for (auto& pipeCI : pipeCIs) {
        pipes.emplace_back(vkCtx, descLayout, pipeCI);
    }

    vk::SemaphoreTypeCreateInfo timelineCI {
        .semaphoreType = vk::SemaphoreType::eTimeline,
        .initialValue = 0,
    };
    vk::SemaphoreCreateInfo semCI {
        .pNext = &timelineCI,
    };
    // renderFinishedSem = vkCtx.dev.createSemaphore(semCI);

    fence = vkCtx.dev.createFence({});

    createComposePipeline(vkCtx);
}

void Renderer::createComposePipeline(VkContext const& vkCtx) {
    // Clamp, not repeat: a layer sampled at its bounds' edge must not pick up
    // the opposite edge of the texture.
    composeSampler = vkCtx.dev.createSampler({
        .magFilter = vk::Filter::eLinear,
        .minFilter = vk::Filter::eLinear,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge,
        .borderColor = vk::BorderColor::eFloatTransparentBlack,
    });

    vk::DescriptorSetLayoutBinding bindings[3] = {
        {
            .binding = 0,
            .descriptorType = vk::DescriptorType::eCombinedImageSampler,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .pImmutableSamplers = &composeSampler,
        },
        {
            .binding = 1,
            .descriptorType = vk::DescriptorType::eCombinedImageSampler,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .pImmutableSamplers = &composeSampler,
        },
        {
            .binding = 2,
            .descriptorType = vk::DescriptorType::eStorageImage,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
        },
    };
    composeDescLayout = vkCtx.dev.createDescriptorSetLayout({
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = 3,
        .pBindings = bindings,
    });

    vk::PushConstantRange pushRange {
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(ComposeParams),
    };
    composePipeLayout = vkCtx.dev.createPipelineLayout({
        .setLayoutCount = 1,
        .pSetLayouts = &composeDescLayout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushRange,
    });

    composeShader = vkCtx.dev.createShaderModule({
        .codeSize = COMPOSE_SHADER_COMP_SPV_LEN,
        .pCode = reinterpret_cast<u32 const*>(COMPOSE_SHADER_COMP_SPV_PTR),
    });
    vk::ComputePipelineCreateInfo pipeCI {
        .stage = {
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = composeShader,
            .pName = "main",
        },
        .layout = composePipeLayout,
    };
    auto [result, created] = vkCtx.dev.createComputePipelines({}, pipeCI);
    if (result != vk::Result::eSuccess) {
        throw std::runtime_error("failed to create the layer composition pipeline");
    }
    composePipe = created[0];
}

Image* Renderer::findLayerImage(u64 key) {
    auto it = layerImages.find(key);
    return it == layerImages.end() ? nullptr : &it->second;
}

Image* Renderer::importLayerImage(
    VkContext const& ctx, u64 key, int fd, vk::Format format, vk::Extent2D extent
) {
    if (auto* existing = findLayerImage(key)) {
        close(fd);
        return existing;
    }
    try {
        auto img = createImage(ctx, makeImportImageCI(format, extent), fd, unormFormatOf(format));
        return &layerImages.emplace(key, img).first->second;
    } catch (...) {
        // createImage only hands the fd to Vulkan once the allocation succeeds.
        close(fd);
        throw;
    }
}

void Renderer::evictLayerImages(VkContext const& ctx, std::vector<u64> const& keys) {
    bool waited = false;
    for (auto key : keys) {
        auto it = layerImages.find(key);
        if (it == layerImages.end()) {
            continue;
        }
        if (!waited) {
            ctx.dev.waitIdle();
            waited = true;
        }
        it->second.destroy(ctx);
        layerImages.erase(it);
    }
}

void Renderer::render(
    VkContext& vkCtx,
    u32 leftIdx,
    u32 rightIdx,
    int const waitFds[2],
    std::vector<ComposeLayer> const* layers
) {
    // Import the input writers' sync files as temporary binary semaphores;
    // the submission below waits on them at the transfer stage, so the eye
    // copies start exactly when the writes complete.
    vk::Semaphore importedSems[2] = {};
    u32 importedCount = 0;
    if (waitFds != nullptr) {
        for (int e = 0; e < 2; ++e) {
            if (waitFds[e] < 0) {
                continue;
            }
            vk::Semaphore sem = vkCtx.dev.createSemaphore({});
            vk::ImportSemaphoreFdInfoKHR importInfo {
                .semaphore = sem,
                .flags = vk::SemaphoreImportFlagBits::eTemporary,
                .handleType = vk::ExternalSemaphoreHandleTypeFlagBits::eSyncFd,
                .fd = waitFds[e],
            };
            if (vkCtx.dev.importSemaphoreFdKHR(&importInfo, vkCtx.dispatch)
                == vk::Result::eSuccess) {
                importedSems[importedCount++] = sem;
            } else {
                vkCtx.dev.destroy(sem);
                close(waitFds[e]);
            }
        }
    }

    vk::CommandBufferBeginInfo beginInfo {};
    cmdBuf.begin(beginInfo);

    // Writing timestamps on a queue without timestamp support is invalid.
    if (vkCtx.meta.timestamps) {
        cmdBuf.resetQueryPool(timestampPool, 0, 2);
        cmdBuf.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, timestampPool, 0);
    }

    auto flushBarriers = [&](std::vector<vk::ImageMemoryBarrier>& barriers,
                             vk::PipelineStageFlags srcStage,
                             vk::PipelineStageFlags dstStage) {
        if (!barriers.empty()) {
            cmdBuf.pipelineBarrier(srcStage, dstStage, {}, {}, {}, barriers);
            barriers.clear();
        }
    };

    auto transitionImage = [&](Image& image,
                               vk::ImageLayout newLayout,
                               vk::AccessFlags srcAccessMask,
                               vk::AccessFlags dstAccessMask,
                               std::vector<vk::ImageMemoryBarrier>& barriers) {
        if (image.layout == newLayout) {
            return;
        }

        barriers.push_back(vk::ImageMemoryBarrier {
            .srcAccessMask = srcAccessMask,
            .dstAccessMask = dstAccessMask,
            .oldLayout = image.layout,
            .newLayout = newLayout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image.image,
            .subresourceRange {
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        });
        image.layout = newLayout;
    };

    std::vector<vk::ImageMemoryBarrier> barriers;
    Image* prev = nullptr;

    // Copy the left and right eye images into the first working image.
    Image* stageOut = pipes.empty() ? &output.image : &stagingImgs[0];
    bool const compose = layers != nullptr && !layers->empty();
    if (compose) {
        // Every layer's textures are read by the compose shader; the stereo
        // image is written by it.
        for (auto const& layer : *layers) {
            Image* l = layer.left ? layer.left : &inputImages[leftIdx];
            Image* r = layer.right ? layer.right : &inputImages[rightIdx];
            transitionImage(
                *l,
                vk::ImageLayout::eGeneral,
                vk::AccessFlagBits::eNone,
                vk::AccessFlagBits::eShaderRead,
                barriers
            );
            transitionImage(
                *r,
                vk::ImageLayout::eGeneral,
                vk::AccessFlagBits::eNone,
                vk::AccessFlagBits::eShaderRead,
                barriers
            );
        }
        transitionImage(
            *stageOut,
            vk::ImageLayout::eGeneral,
            vk::AccessFlagBits::eNone,
            vk::AccessFlagBits::eShaderWrite,
            barriers
        );
        flushBarriers(
            barriers,
            vk::PipelineStageFlagBits::eBottomOfPipe,
            vk::PipelineStageFlagBits::eComputeShader
        );

        cmdBuf.bindPipeline(vk::PipelineBindPoint::eCompute, composePipe);
        vk::Extent3D const target { eyeExtent.width * 2, eyeExtent.height, 1 };
        for (usize i = 0; i < layers->size(); ++i) {
            auto const& layer = (*layers)[i];
            Image* l = layer.left ? layer.left : &inputImages[leftIdx];
            Image* r = layer.right ? layer.right : &inputImages[rightIdx];

            vk::DescriptorImageInfo leftInfo {
                .imageView = l->view,
                .imageLayout = vk::ImageLayout::eGeneral,
            };
            vk::DescriptorImageInfo rightInfo {
                .imageView = r->view,
                .imageLayout = vk::ImageLayout::eGeneral,
            };
            vk::DescriptorImageInfo outInfo {
                .imageView = stageOut->view,
                .imageLayout = vk::ImageLayout::eGeneral,
            };
            vk::WriteDescriptorSet writes[3] = {
                {
                    .dstBinding = 0,
                    .descriptorCount = 1,
                    .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                    .pImageInfo = &leftInfo,
                },
                {
                    .dstBinding = 1,
                    .descriptorCount = 1,
                    .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                    .pImageInfo = &rightInfo,
                },
                {
                    .dstBinding = 2,
                    .descriptorCount = 1,
                    .descriptorType = vk::DescriptorType::eStorageImage,
                    .pImageInfo = &outInfo,
                },
            };
            cmdBuf.pushDescriptorSetKHR(
                vk::PipelineBindPoint::eCompute, composePipeLayout, 0, writes, vkCtx.dispatch
            );

            ComposeParams params = layer.params;
            params.first = i == 0 ? 1 : 0;
            params.targetW = target.width;
            params.targetH = target.height;
            cmdBuf.pushConstants(
                composePipeLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params
            );
            cmdBuf.dispatch((target.width + 7) / 8, (target.height + 7) / 8, 1);

            // The next layer blends over what this one wrote.
            vk::ImageMemoryBarrier blendBarrier {
                .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = stageOut->image,
                .subresourceRange = { vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1 },
            };
            cmdBuf.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eComputeShader,
                {},
                {},
                {},
                blendBarrier
            );
        }
    } else {
        transitionImage(
            inputImages[leftIdx],
            vk::ImageLayout::eGeneral,
            vk::AccessFlagBits::eNone,
            vk::AccessFlagBits::eTransferRead,
            barriers
        );
        transitionImage(
            inputImages[rightIdx],
            vk::ImageLayout::eGeneral,
            vk::AccessFlagBits::eNone,
            vk::AccessFlagBits::eTransferRead,
            barriers
        );
        transitionImage(
            *stageOut,
            vk::ImageLayout::eGeneral,
            vk::AccessFlagBits::eNone,
            vk::AccessFlagBits::eTransferWrite,
            barriers
        );

        flushBarriers(
            barriers, vk::PipelineStageFlagBits::eBottomOfPipe, vk::PipelineStageFlagBits::eTransfer
        );

        vk::ImageSubresourceLayers subresLayout {
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        };

        // Core vkCmdCopyImage: the copy_commands2 entry point needs an extension
        // some drivers do not list.
        vk::ImageCopy leftCopy {
            .srcSubresource = subresLayout,
            .srcOffset = {},
            .dstSubresource = subresLayout,
            .dstOffset = {},
            .extent = {
                .width = eyeExtent.width,
                .height = eyeExtent.height,
                .depth = 1,
            },
        };
        cmdBuf.copyImage(
            inputImages[leftIdx].image,
            inputImages[leftIdx].layout,
            stageOut->image,
            stageOut->layout,
            leftCopy
        );

        auto rightCopy = leftCopy;
        rightCopy.dstOffset = vk::Offset3D {
            .x = static_cast<int32_t>(eyeExtent.width),
            .y = 0,
            .z = 0,
        };
        cmdBuf.copyImage(
            inputImages[rightIdx].image,
            inputImages[rightIdx].layout,
            stageOut->image,
            stageOut->layout,
            rightCopy
        );
    }

    prev = stageOut;

    PushConstants const pushConstants {
        .warp = warpParams,
        .centerShifts = foveationCenterShifts,
    };

    for (usize pipeIdx = 0; pipeIdx < pipes.size(); ++pipeIdx) {
        u32 stagingIdx = m_stagingCount > 0 ? (pipeIdx + 1) % m_stagingCount : 0;
        Image* nextOut = pipeIdx + 1 == pipes.size() ? &output.image : &stagingImgs[stagingIdx];
        vk::Extent2D targetExtent = (pipeIdx + 1 == pipes.size() || m_pipeFullOut.at(pipeIdx))
            ? outExtent
            : vk::Extent2D {
                .width = eyeExtent.width * 2,
                .height = eyeExtent.height,
            };

        transitionImage(
            *prev,
            vk::ImageLayout::eShaderReadOnlyOptimal,
            vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead,
            barriers
        );
        transitionImage(
            *nextOut,
            vk::ImageLayout::eGeneral,
            vk::AccessFlagBits::eNone,
            vk::AccessFlagBits::eShaderWrite,
            barriers
        );

        flushBarriers(
            barriers,
            vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eComputeShader
        );

        // Fold the head-pose warp into the final pass only so chains with both
        // colour correction and foveated encoding do not warp twice.
        PushConstants passConstants = pushConstants;
        if (pipeIdx + 1 != pipes.size()) {
            passConstants.warp.enabled = 0;
        }
        if (m_pipeDynamicDims.at(pipeIdx)) {
            // centerShifts sits at byte offset 112 of the push block.
            passConstants.centerShifts.left[0] = float(eyeExtent.width * 2);
            passConstants.centerShifts.left[1] = float(eyeExtent.height);
            passConstants.centerShifts.right[0] = float(outExtent.width);
            passConstants.centerShifts.right[1] = float(outExtent.height);
        }
        if (pipeIdx + 1 == pipes.size()) {
            passConstants.grain[0] = grainAmount;
            passConstants.grain[1] = float(m_grainFrame++ % 2048u) * 13.7f;
            passConstants.grain[2] = grainAnimate ? 1.0f : 0.0f;
            passConstants.grain[3] = float(
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch()
                ).count()
            );
        } else {
            passConstants.grain[0] = 0.f;
        }
        pipes[pipeIdx].render(
            vkCtx, cmdBuf, prev->view, nextOut->view, targetExtent, passConstants
        );
        prev = nextOut;
    }

    if (vkCtx.meta.timestamps) {
        cmdBuf.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, timestampPool, 1);
    }

    cmdBuf.end();

    // vk::TimelineSemaphoreSubmitInfo timelineInfo {
    //     .waitSemaphoreValueCount = 1,
    //     .pWaitSemaphoreValues = &waitValue,
    // };
    // The first reads are the eye copies (transfer) or the compose pass
    // (compute), depending on the path taken.
    vk::PipelineStageFlags waitStages[2] = {
        vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader,
    };
    vk::SubmitInfo submitInfo {
        // .pNext = &timelineInfo,
        .waitSemaphoreCount = importedCount, .pWaitSemaphores = importedSems,
        .pWaitDstStageMask = waitStages,     .commandBufferCount = 1,
        .pCommandBuffers = &cmdBuf,
    };

    vkCtx.useQueue([&](auto& queue) { queue.submit(submitInfo, fence); });
    // The fence wait below also orders the destruction of the temporary
    // imported semaphores: the queue waits on them until the submission
    // finishes, so destroying them earlier would be a use after free.
    // Not inside assert(): with NDEBUG the wait itself would be compiled out
    // and the encoder would read a frame the GPU has not finished.
    auto waitResult = vkCtx.dev.waitForFences(fence, true, UINT64_MAX);
    vkCtx.dev.resetFences(fence);

    for (u32 i = 0; i < importedCount; ++i) {
        vkCtx.dev.destroy(importedSems[i]);
    }

    if (waitResult != vk::Result::eSuccess) {
        throw std::runtime_error("render fence wait failed: " + vk::to_string(waitResult));
    }
}

void Renderer::createInputs(VkContext const& vkCtx, RendererCreateInfo& createInfo) {
    eyeExtent = createInfo.inputEyeExtent;

    vk::Format unormFormat = unormFormatOf(createInfo.format);
    vk::ImageCreateInfo inputImgCI = makeInputImageCI(createInfo);

    for (u32 i = 0; i < ImageCount; ++i) {
        inputImages[i] = createImage(vkCtx, inputImgCI, createInfo.inputImgFds[i], unormFormat);
    }

    // Everything downstream is UNORM regardless of the input format: the
    // copy moves raw bytes, the shaders imageStore through rgba8, and the
    // encoder consumes raw bytes with no notion of sRGB.
    // stagingImgs[0] is always stageOut (input eye copy / compose output), so it MUST
    // be allocated at exact input stereo extent regardless of encode resolution.
    // Index 1 holds EASU's intermediate at outExtent when a fullOut pipe exists.
    bool const anyFullOut = std::any_of(
        m_pipeFullOut.begin(), m_pipeFullOut.end(), [](bool b) { return b; }
    );
    for (u32 i = 0; i < StagingImgCount; ++i) {
        auto stagingImgCI = inputImgCI;
        stagingImgCI.flags = {};
        stagingImgCI.format = unormFormat;
        stagingImgCI.usage = inputImgCI.usage | vk::ImageUsageFlagBits::eTransferDst
            | vk::ImageUsageFlagBits::eStorage;
        stagingImgCI.extent.width = (i == 1 && anyFullOut)
            ? createInfo.outputExtent.width
            : eyeExtent.width * 2;
        stagingImgCI.extent.height = (i == 1 && anyFullOut)
            ? createInfo.outputExtent.height
            : eyeExtent.height;
        stagingImgs[i] = createImage(vkCtx, stagingImgCI);
    }
}

void Renderer::replaceInputs(VkContext const& ctx, RendererCreateInfo& createInfo) {
    // render() waits for its fence and the encoder copy is synchronous, but
    // be certain nothing still reads the images being dropped.
    ctx.dev.waitIdle();

    for (auto& img : inputImages) {
        img.destroy(ctx);
        img = {};
    }
    for (auto& img : stagingImgs) {
        img.destroy(ctx);
        img = {};
    }

    createInputs(ctx, createInfo);
}

void Renderer::destroy(VkContext const& ctx) {
    // ctx.dev.destroy(renderFinishedSem);

    for (auto& [key, img] : layerImages) {
        img.destroy(ctx);
    }
    layerImages.clear();
    ctx.dev.destroy(composePipe);
    ctx.dev.destroy(composePipeLayout);
    ctx.dev.destroy(composeDescLayout);
    ctx.dev.destroy(composeShader);
    ctx.dev.destroy(composeSampler);

    for (auto& pipe : pipes) {
        pipe.destroy(ctx);
    }

    ctx.dev.destroy(fence);
    ctx.dev.destroy(descLayout);
    ctx.dev.destroy(sampler);

    ctx.dev.destroy(cmdPool);
    ctx.dev.destroy(timestampPool);

    output.destroy(ctx);

    for (auto& img : stagingImgs) {
        img.destroy(ctx);
    }

    for (auto& img : inputImages) {
        img.destroy(ctx);
    }
}

}
