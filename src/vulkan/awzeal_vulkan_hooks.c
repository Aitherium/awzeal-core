/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * awzeal_vulkan_hooks.c -- Zero-SDK pure-C Vulkan 1.1+ Compute backend for bonsai.c (`bz_gpu_hooks_t`).
 *
 * - Dynamically loads `libvulkan.so.1` via dlopen() — compiles with plain `gcc` and zero Vulkan SDK.
 * - Supports all 5 awzeal-core quantization formats: PTQ1_0 (143), PQ2_0 (142), Q2_0 (42),
 *   Q1_0 (41), and Q8_0 (8) across AMD RDNA, Intel Arc/iGPU, Apple MoltenVK, NVIDIA, and Lavapipe.
 * - Prefers directly mapped DEVICE_LOCAL | HOST_VISIBLE (ReBAR / unified RAM) memory; falls back
 *   to staging transfer into DEVICE_LOCAL VRAM on non-ReBAR discrete cards.
 * - Persistent 640-slot weight buffer cache keyed by host `w_data` pointer (uploads once per tensor).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "portable/bonsai.h"
#include "vulkan/vk_min.h"
#include "vulkan/awzeal_matmul_spv.h"

#define TYPE_Q8_0   8u
#define TYPE_Q1_0   41u
#define TYPE_Q2_0   42u
#define TYPE_PQ2_0  142u
#define TYPE_PTQ1_0 143u

#define VK_WCACHE_SLOTS 640

typedef struct {
    uint32_t w_type;
    uint32_t T;
    uint32_t r0;
    uint32_t r1;
    uint32_t K;
    uint32_t ostride;
    uint32_t mode;
    uint32_t n_cand;
} VkMatmulParams;

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    size_t         size;
    void          *mapped;
    int            device_local;
} VkBuf;

typedef struct {
    const void     *host_ptr;
    size_t          bytes;
    uint32_t        w_type;
    uint64_t        head_sig;
    uint64_t        tail_sig;
    VkBuf           gpu;
    VkDescriptorSet ds;
    uint64_t        ds_gen;
} VkWSlot;

/* Dynamic Vulkan function pointers */
typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void     (*PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void     (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDevicePropertiesMin *);
typedef void     (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef void     (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef void     (*PFN_vkDestroyDevice)(VkDevice, const void *);
typedef void     (*PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (*PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void     (*PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
typedef void     (*PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (*PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void     (*PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (*PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
typedef void     (*PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (*PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
typedef void     (*PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void *);
typedef VkResult (*PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
typedef VkResult (*PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
typedef VkResult (*PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
typedef VkResult (*PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
typedef VkResult (*PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
typedef void     (*PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
typedef VkResult (*PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
typedef VkResult (*PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (*PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef VkResult (*PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (*PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef void     (*PFN_vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
typedef void     (*PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
typedef void     (*PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
typedef void     (*PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void     (*PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
typedef void     (*PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
typedef VkResult (*PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
typedef VkResult (*PFN_vkResetFences)(VkDevice, uint32_t, const VkFence *);
typedef VkResult (*PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (*PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);

typedef struct {
    void *so;
    PFN_vkGetInstanceProcAddr                  get_proc;
    PFN_vkCreateInstance                       CreateInstance;
    PFN_vkDestroyInstance                      DestroyInstance;
    PFN_vkEnumeratePhysicalDevices             EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties          GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties    GetPhysicalDeviceMemoryProperties;
    PFN_vkCreateDevice                         CreateDevice;
    PFN_vkDestroyDevice                        DestroyDevice;
    PFN_vkGetDeviceQueue                       GetDeviceQueue;
    PFN_vkCreateBuffer                         CreateBuffer;
    PFN_vkDestroyBuffer                        DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements          GetBufferMemoryRequirements;
    PFN_vkAllocateMemory                       AllocateMemory;
    PFN_vkFreeMemory                           FreeMemory;
    PFN_vkBindBufferMemory                     BindBufferMemory;
    PFN_vkMapMemory                            MapMemory;
    PFN_vkUnmapMemory                          UnmapMemory;
    PFN_vkCreateShaderModule                   CreateShaderModule;
    PFN_vkDestroyShaderModule                  DestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout            CreateDescriptorSetLayout;
    PFN_vkCreatePipelineLayout                 CreatePipelineLayout;
    PFN_vkCreateComputePipelines               CreateComputePipelines;
    PFN_vkCreateDescriptorPool                 CreateDescriptorPool;
    PFN_vkAllocateDescriptorSets               AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets                 UpdateDescriptorSets;
    PFN_vkCreateCommandPool                    CreateCommandPool;
    PFN_vkAllocateCommandBuffers               AllocateCommandBuffers;
    PFN_vkResetCommandBuffer                   ResetCommandBuffer;
    PFN_vkBeginCommandBuffer                   BeginCommandBuffer;
    PFN_vkEndCommandBuffer                     EndCommandBuffer;
    PFN_vkCmdBindPipeline                      CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets                CmdBindDescriptorSets;
    PFN_vkCmdPushConstants                     CmdPushConstants;
    PFN_vkCmdDispatch                          CmdDispatch;
    PFN_vkCmdCopyBuffer                        CmdCopyBuffer;
    PFN_vkCmdPipelineBarrier                   CmdPipelineBarrier;
    PFN_vkCreateFence                          CreateFence;
    PFN_vkResetFences                          ResetFences;
    PFN_vkWaitForFences                        WaitForFences;
    PFN_vkQueueSubmit                          QueueSubmit;

    VkInstance                        instance;
    VkPhysicalDevice                  phys;
    VkPhysicalDeviceMemoryProperties  mem_props;
    char                              device_name[256];
    uint32_t                          device_type;
    uint32_t                          qfam;
    VkDevice                          dev;
    VkQueue                           queue;
    VkDescriptorSetLayout             ds_layout;
    VkPipelineLayout                  pipe_layout;
    VkPipeline                        pipeline;
    VkDescriptorPool                  ds_pool;
    VkDescriptorSet                   ds;
    VkCommandPool                     cmd_pool;
    VkCommandBuffer                   cmd;
    VkFence                           fence;

    VkBuf b_act_d;
    VkBuf b_act_qs;
    VkBuf b_out;
    VkBuf b_cand;
    VkBuf b_stage;
    uint64_t buf_gen;

    VkWSlot  wcache[VK_WCACHE_SLOTS];
    uint32_t wcache_n;

    /* Pending async submit state */
    float   *pending_host_out;
    uint32_t pending_T;
    uint32_t pending_n_cols;
    uint32_t pending_ostride;
    uint64_t pending_t0_ns;

    uint32_t gpu_permille;
    uint64_t stat_uploads;
    uint64_t stat_upload_bytes;
    uint64_t stat_calls;
    uint64_t stat_subset_calls;
} AwzealVkCtx;

static AwzealVkCtx g_vk;
static int g_vk_ready = 0;

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int find_mem_type(const AwzealVkCtx *c, uint32_t type_bits, VkFlags required, VkFlags preferred) {
    int fallback = -1;
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; i++) {
        if (!(type_bits & (1u << i))) continue;
        VkFlags pf = c->mem_props.memoryTypes[i].propertyFlags;
        if ((pf & required) != required) continue;
        if ((pf & preferred) == preferred) return (int)i;
        if (fallback < 0) fallback = (int)i;
    }
    return fallback;
}

static void vkbuf_destroy(AwzealVkCtx *c, VkBuf *b) {
    if (b->mapped && b->mem) {
        c->UnmapMemory(c->dev, b->mem);
        b->mapped = NULL;
    }
    if (b->buf) { c->DestroyBuffer(c->dev, b->buf, NULL); b->buf = VK_NULL_HANDLE; }
    if (b->mem) { c->FreeMemory(c->dev, b->mem, NULL); b->mem = VK_NULL_HANDLE; }
    b->size = 0;
}

static int vkbuf_create(AwzealVkCtx *c, VkBuf *b, size_t size, VkFlags usage, int host_map, int want_device_local) {
    if (size < 16) size = 16;
    size = (size + 255u) & ~(size_t)255u;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = (VkDeviceSize)size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (c->CreateBuffer(c->dev, &bci, NULL, &b->buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    c->GetBufferMemoryRequirements(c->dev, b->buf, &req);

    int mt = -1;
    if (host_map) {
        VkFlags req_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkFlags pref_flags = (want_device_local == 2)
            ? (req_flags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
            : (want_device_local ? (req_flags | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) : req_flags);
        mt = find_mem_type(c, req.memoryTypeBits, req_flags, pref_flags);
    } else {
        mt = find_mem_type(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt < 0) {
            mt = find_mem_type(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        }
    }
    if (mt < 0) {
        c->DestroyBuffer(c->dev, b->buf, NULL);
        b->buf = VK_NULL_HANDLE;
        return -2;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (c->AllocateMemory(c->dev, &mai, NULL, &b->mem) != VK_SUCCESS) {
        c->DestroyBuffer(c->dev, b->buf, NULL);
        b->buf = VK_NULL_HANDLE;
        return -3;
    }
    if (c->BindBufferMemory(c->dev, b->buf, b->mem, 0) != VK_SUCCESS) {
        vkbuf_destroy(c, b);
        return -4;
    }
    b->size = size;
    b->device_local = (c->mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    if (host_map) {
        if (c->MapMemory(c->dev, b->mem, 0, (VkDeviceSize)size, 0, &b->mapped) != VK_SUCCESS) {
            vkbuf_destroy(c, b);
            return -5;
        }
    } else {
        b->mapped = NULL;
    }
    return 0;
}

static int ensure_host_buf(AwzealVkCtx *c, VkBuf *b, size_t need, VkFlags usage, int want_dl) {
    if (b->buf && b->size >= need) return 0;
    vkbuf_destroy(c, b);
    int rc = vkbuf_create(c, b, need, usage, 1, want_dl);
    if (rc == 0) c->buf_gen++;
    return rc;
}

static int upload_via_staging(AwzealVkCtx *c, VkBuffer dst, const void *src, size_t bytes) {
    if (ensure_host_buf(c, &c->b_stage, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0) != 0) return -1;
    memcpy(c->b_stage.mapped, src, bytes);

    c->ResetCommandBuffer(c->cmd, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (c->BeginCommandBuffer(c->cmd, &bi) != VK_SUCCESS) return -2;

    VkBufferCopy region = { 0, 0, (VkDeviceSize)bytes };
    c->CmdCopyBuffer(c->cmd, c->b_stage.buf, dst, 1, &region);
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    c->CmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, NULL, 0, NULL);
    if (c->EndCommandBuffer(c->cmd) != VK_SUCCESS) return -3;

    c->ResetFences(c->dev, 1, &c->fence);
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c->cmd;
    if (c->QueueSubmit(c->queue, 1, &si, c->fence) != VK_SUCCESS) return -4;
    if (c->WaitForFences(c->dev, 1, &c->fence, 1, 60000000000ULL) != VK_SUCCESS) return -5;
    return 0;
}

static VkWSlot *wcache_lookup_or_upload(AwzealVkCtx *c, const void *w_data, size_t bytes, uint32_t w_type) {
    uint64_t head_sig = 0, tail_sig = 0;
    if (bytes >= 8) {
        memcpy(&head_sig, w_data, 8);
        memcpy(&tail_sig, (const uint8_t *)w_data + bytes - 8, 8);
    }
    for (uint32_t i = 0; i < c->wcache_n; i++) {
        if (c->wcache[i].host_ptr == w_data && c->wcache[i].bytes == bytes &&
            c->wcache[i].w_type == w_type &&
            c->wcache[i].head_sig == head_sig && c->wcache[i].tail_sig == tail_sig) {
            return &c->wcache[i];
        }
    }
    if (c->wcache_n >= VK_WCACHE_SLOTS) return NULL;
    VkWSlot *slot = &c->wcache[c->wcache_n];
    memset(slot, 0, sizeof(*slot));

    /* Prefer directly mapped DEVICE_LOCAL | HOST_VISIBLE (ReBAR / unified memory);
     * if unavailable, allocate DEVICE_LOCAL + staging copy. */
    int rc = vkbuf_create(c, &slot->gpu, bytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          1, 1);
    if (rc == 0 && slot->gpu.device_local && slot->gpu.mapped) {
        memcpy(slot->gpu.mapped, w_data, bytes);
    } else {
        if (rc == 0) vkbuf_destroy(c, &slot->gpu);
        rc = vkbuf_create(c, &slot->gpu, bytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          0, 1);
        if (rc != 0) return NULL;
        if (upload_via_staging(c, slot->gpu.buf, w_data, bytes) != 0) {
            vkbuf_destroy(c, &slot->gpu);
            return NULL;
        }
    }
    slot->host_ptr = w_data;
    slot->bytes = bytes;
    slot->w_type = w_type;
    slot->head_sig = head_sig;
    slot->tail_sig = tail_sig;
    slot->ds = VK_NULL_HANDLE;
    slot->ds_gen = 0;
    {
        VkDescriptorSetAllocateInfo dsai;
        memset(&dsai, 0, sizeof(dsai));
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = c->ds_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &c->ds_layout;
        if (c->AllocateDescriptorSets(c->dev, &dsai, &slot->ds) != VK_SUCCESS) {
            slot->ds = c->ds;
        }
    }
    c->wcache_n++;
    c->stat_uploads++;
    c->stat_upload_bytes += bytes;
    return slot;
}

static int dispatch_shader(
    AwzealVkCtx *c, VkWSlot *slot,
    const VkMatmulParams *params, uint32_t wg_x, uint32_t wg_y
) {
    VkDescriptorSet ds = slot->ds ? slot->ds : c->ds;
    if (slot->ds == c->ds || slot->ds_gen != c->buf_gen) {
        VkDescriptorBufferInfo bi[5];
        bi[0].buffer = slot->gpu.buf;  bi[0].offset = 0; bi[0].range = VK_WHOLE_SIZE;
        bi[1].buffer = c->b_act_d.buf; bi[1].offset = 0; bi[1].range = VK_WHOLE_SIZE;
        bi[2].buffer = c->b_act_qs.buf;bi[2].offset = 0; bi[2].range = VK_WHOLE_SIZE;
        bi[3].buffer = c->b_out.buf;   bi[3].offset = 0; bi[3].range = VK_WHOLE_SIZE;
        bi[4].buffer = c->b_cand.buf;  bi[4].offset = 0; bi[4].range = VK_WHOLE_SIZE;

        VkWriteDescriptorSet writes[5];
        memset(writes, 0, sizeof(writes));
        for (uint32_t i = 0; i < 5; i++) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bi[i];
        }
        c->UpdateDescriptorSets(c->dev, 5, writes, 0, NULL);
        slot->ds_gen = c->buf_gen;
    }

    c->ResetCommandBuffer(c->cmd, 0);
    VkCommandBufferBeginInfo cbi;
    memset(&cbi, 0, sizeof(cbi));
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (c->BeginCommandBuffer(c->cmd, &cbi) != VK_SUCCESS) return -1;

    VkMemoryBarrier mb_in;
    memset(&mb_in, 0, sizeof(mb_in));
    mb_in.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb_in.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    mb_in.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    c->CmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb_in, 0, NULL, 0, NULL);

    c->CmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeline);
    c->CmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_layout, 0, 1, &ds, 0, NULL);
    c->CmdPushConstants(c->cmd, c->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*params), params);
    c->CmdDispatch(c->cmd, wg_x, wg_y, 1);

    VkMemoryBarrier mb_out;
    memset(&mb_out, 0, sizeof(mb_out));
    mb_out.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb_out.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb_out.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    c->CmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          0, 1, &mb_out, 0, NULL, 0, NULL);
    if (c->EndCommandBuffer(c->cmd) != VK_SUCCESS) return -2;

    c->ResetFences(c->dev, 1, &c->fence);
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c->cmd;
    if (c->QueueSubmit(c->queue, 1, &si, c->fence) != VK_SUCCESS) return -3;
    return 0;
}

static size_t blk_bytes_for_type(uint32_t w_type) {
    if (w_type == TYPE_PTQ1_0) return 28u;
    if (w_type == TYPE_PQ2_0 || w_type == TYPE_Q2_0) return 34u;
    if (w_type == TYPE_Q1_0) return 18u;
    if (w_type == TYPE_Q8_0) return 136u;
    return 0u;
}

static uint32_t vk_split_rows(void *vctx, uint32_t total_rows) {
    AwzealVkCtx *c = (AwzealVkCtx *)vctx;
    uint32_t g = (uint32_t)(((uint64_t)total_rows * c->gpu_permille) / 1000u);
    if (c->gpu_permille >= 1000u) return total_rows;
    return g;
}

static int vk_matmul_submit(
    void *vctx, const void *w_data, uint32_t w_type,
    uint32_t M, uint32_t K, uint32_t r0, uint32_t r1,
    const uint32_t *act_d, const int8_t *act_qs,
    uint32_t T, float *out, uint32_t ostride
) {
    AwzealVkCtx *c = (AwzealVkCtx *)vctx;
    size_t blk_bytes = blk_bytes_for_type(w_type);
    if (blk_bytes == 0u || r0 >= r1 || T == 0u || (K & 127u) != 0u) return -1;

    size_t w_bytes = (size_t)M * (size_t)(K >> 7) * blk_bytes;
    VkWSlot *slot = wcache_lookup_or_upload(c, w_data, w_bytes, w_type);
    if (!slot) return -2;

    size_t n_q8 = (size_t)T * (size_t)(K >> 5);
    size_t ad_b = n_q8 * sizeof(uint32_t);
    size_t aq_b = n_q8 * 32u;
    size_t n_cols = (size_t)(r1 - r0);
    size_t out_b = (size_t)T * n_cols * sizeof(float);

    if (ensure_host_buf(c, &c->b_act_d,  ad_b,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -3;
    if (ensure_host_buf(c, &c->b_act_qs, aq_b,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -3;
    if (ensure_host_buf(c, &c->b_out,    out_b, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 2) != 0) return -3;
    if (ensure_host_buf(c, &c->b_cand,   16u,   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -3;

    memcpy(c->b_act_d.mapped, act_d, ad_b);
    memcpy(c->b_act_qs.mapped, act_qs, aq_b);

    VkMatmulParams p = { w_type, T, r0, r1, K, (uint32_t)n_cols, 0u, 0u };
    uint32_t wg_x = (uint32_t)((n_cols + 3u) >> 2);
    c->pending_t0_ns = mono_ns();
    if (dispatch_shader(c, slot, &p, wg_x, T) != 0) {
        return -4;
    }

    c->pending_host_out = out;
    c->pending_T = T;
    c->pending_n_cols = (uint32_t)n_cols;
    c->pending_ostride = ostride;
    c->stat_calls++;
    return 0;
}

static int vk_matmul_sync(void *vctx, uint64_t *out_gpu_us) {
    AwzealVkCtx *c = (AwzealVkCtx *)vctx;
    if (c->WaitForFences(c->dev, 1, &c->fence, 1, 60000000000ULL) != VK_SUCCESS) return -1;
    uint64_t dt_us = (mono_ns() - c->pending_t0_ns) / 1000ULL;
    if (out_gpu_us) *out_gpu_us = dt_us;

    const float *src = (const float *)c->b_out.mapped;
    if (c->pending_ostride == c->pending_n_cols) {
        memcpy(c->pending_host_out, src, (size_t)c->pending_T * c->pending_n_cols * sizeof(float));
    } else {
        for (uint32_t t = 0; t < c->pending_T; t++) {
            memcpy(c->pending_host_out + (size_t)t * c->pending_ostride,
                   src + (size_t)t * c->pending_n_cols,
                   (size_t)c->pending_n_cols * sizeof(float));
        }
    }
    return 0;
}

static int vk_matmul_subset(
    void *vctx, const void *w_data, uint32_t w_type,
    uint32_t M, uint32_t K,
    const int32_t *cand_ids, uint32_t n_cand,
    const uint32_t *act_d, const int8_t *act_qs,
    float *out_scores
) {
    AwzealVkCtx *c = (AwzealVkCtx *)vctx;
    size_t blk_bytes = blk_bytes_for_type(w_type);
    if (blk_bytes == 0u || n_cand == 0u || (K & 127u) != 0u) return -1;

    size_t w_bytes = (size_t)M * (size_t)(K >> 7) * blk_bytes;
    VkWSlot *slot = wcache_lookup_or_upload(c, w_data, w_bytes, w_type);
    if (!slot) return -2;

    size_t n_q8 = (size_t)(K >> 5);
    size_t ad_b = n_q8 * sizeof(uint32_t);
    size_t aq_b = n_q8 * 32u;
    size_t out_b = (size_t)n_cand * sizeof(float);
    size_t cand_b = (size_t)n_cand * sizeof(int32_t);

    if (ensure_host_buf(c, &c->b_act_d,  ad_b,   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -3;
    if (ensure_host_buf(c, &c->b_act_qs, aq_b,   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -3;
    if (ensure_host_buf(c, &c->b_out,    out_b,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 2) != 0) return -3;
    if (ensure_host_buf(c, &c->b_cand,   cand_b, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -3;

    memcpy(c->b_act_d.mapped, act_d, ad_b);
    memcpy(c->b_act_qs.mapped, act_qs, aq_b);
    memcpy(c->b_cand.mapped, cand_ids, cand_b);

    VkMatmulParams p = { w_type, 1u, 0u, M, K, n_cand, 1u, n_cand };
    uint32_t wg_x = (n_cand + 3u) >> 2;
    if (dispatch_shader(c, slot, &p, wg_x, 1u) != 0) {
        return -4;
    }
    if (c->WaitForFences(c->dev, 1, &c->fence, 1, 60000000000ULL) != VK_SUCCESS) return -5;
    memcpy(out_scores, c->b_out.mapped, out_b);
    c->stat_subset_calls++;
    return 0;
}

#define LOAD_VK(inst, name) do { \
    c->name = (PFN_vk##name)c->get_proc((inst), "vk" #name); \
    if (!c->name) return -10; \
} while (0)

static int init_vulkan_context(AwzealVkCtx *c) {
    memset(c, 0, sizeof(*c));
    static const char *libs[] = {
#if defined(__APPLE__)
        "libMoltenVK.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib",
        "/usr/local/lib/libMoltenVK.dylib",
        "libvulkan.1.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
#endif
        "libvulkan.so.1",
        "libvulkan.so",
        NULL
    };
    for (int i = 0; libs[i] && !c->so; i++) {
        c->so = dlopen(libs[i], RTLD_NOW | RTLD_LOCAL);
    }
    if (!c->so) return -1;

    c->get_proc = (PFN_vkGetInstanceProcAddr)dlsym(c->so, "vkGetInstanceProcAddr");
    if (!c->get_proc) return -2;

    LOAD_VK(NULL, CreateInstance);
    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "awzeal-core";
    app.pEngineName = "awzeal-vulkan";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (c->CreateInstance(&ici, NULL, &c->instance) != VK_SUCCESS) return -3;

    LOAD_VK(c->instance, DestroyInstance);
    LOAD_VK(c->instance, EnumeratePhysicalDevices);
    LOAD_VK(c->instance, GetPhysicalDeviceProperties);
    LOAD_VK(c->instance, GetPhysicalDeviceQueueFamilyProperties);
    LOAD_VK(c->instance, GetPhysicalDeviceMemoryProperties);
    LOAD_VK(c->instance, CreateDevice);
    LOAD_VK(c->instance, DestroyDevice);
    LOAD_VK(c->instance, GetDeviceQueue);
    LOAD_VK(c->instance, CreateBuffer);
    LOAD_VK(c->instance, DestroyBuffer);
    LOAD_VK(c->instance, GetBufferMemoryRequirements);
    LOAD_VK(c->instance, AllocateMemory);
    LOAD_VK(c->instance, FreeMemory);
    LOAD_VK(c->instance, BindBufferMemory);
    LOAD_VK(c->instance, MapMemory);
    LOAD_VK(c->instance, UnmapMemory);
    LOAD_VK(c->instance, CreateShaderModule);
    LOAD_VK(c->instance, DestroyShaderModule);
    LOAD_VK(c->instance, CreateDescriptorSetLayout);
    LOAD_VK(c->instance, CreatePipelineLayout);
    LOAD_VK(c->instance, CreateComputePipelines);
    LOAD_VK(c->instance, CreateDescriptorPool);
    LOAD_VK(c->instance, AllocateDescriptorSets);
    LOAD_VK(c->instance, UpdateDescriptorSets);
    LOAD_VK(c->instance, CreateCommandPool);
    LOAD_VK(c->instance, AllocateCommandBuffers);
    LOAD_VK(c->instance, ResetCommandBuffer);
    LOAD_VK(c->instance, BeginCommandBuffer);
    LOAD_VK(c->instance, EndCommandBuffer);
    LOAD_VK(c->instance, CmdBindPipeline);
    LOAD_VK(c->instance, CmdBindDescriptorSets);
    LOAD_VK(c->instance, CmdPushConstants);
    LOAD_VK(c->instance, CmdDispatch);
    LOAD_VK(c->instance, CmdCopyBuffer);
    LOAD_VK(c->instance, CmdPipelineBarrier);
    LOAD_VK(c->instance, CreateFence);
    LOAD_VK(c->instance, ResetFences);
    LOAD_VK(c->instance, WaitForFences);
    LOAD_VK(c->instance, QueueSubmit);

    uint32_t ndev = 0;
    if (c->EnumeratePhysicalDevices(c->instance, &ndev, NULL) != VK_SUCCESS || ndev == 0) return -4;
    if (ndev > 16) ndev = 16;
    VkPhysicalDevice devs[16];
    c->EnumeratePhysicalDevices(c->instance, &ndev, devs);

    const char *allow_cpu = getenv("AWZEAL_VK_ALLOW_CPU");
    const char *force_idx = getenv("AWZEAL_VK_DEVICE");
    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < ndev; i++) {
        VkPhysicalDevicePropertiesMin prop;
        memset(&prop, 0, sizeof(prop));
        c->GetPhysicalDeviceProperties(devs[i], &prop);
        int score = 0;
        if (prop.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 300;
        else if (prop.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 200;
        else if (prop.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 100;
        else if (prop.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = (allow_cpu && atoi(allow_cpu) != 0) ? 50 : -1;
        if (force_idx && atoi(force_idx) == (int)i) { best = (int)i; break; }
        if (score > best_score) { best_score = score; best = (int)i; }
    }
    if (best < 0) return -5;
    c->phys = devs[best];

    VkPhysicalDevicePropertiesMin prop;
    memset(&prop, 0, sizeof(prop));
    c->GetPhysicalDeviceProperties(c->phys, &prop);
    snprintf(c->device_name, sizeof(c->device_name), "%s", prop.deviceName);
    c->device_type = prop.deviceType;
    c->GetPhysicalDeviceMemoryProperties(c->phys, &c->mem_props);

    uint32_t nqf = 0;
    c->GetPhysicalDeviceQueueFamilyProperties(c->phys, &nqf, NULL);
    if (nqf == 0) return -6;
    if (nqf > 32) nqf = 32;
    VkQueueFamilyProperties qfs[32];
    c->GetPhysicalDeviceQueueFamilyProperties(c->phys, &nqf, qfs);
    int qfam = -1;
    for (uint32_t i = 0; i < nqf; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) { qfam = (int)i; break; }
    }
    if (qfam < 0) return -7;
    c->qfam = (uint32_t)qfam;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci;
    memset(&dqci, 0, sizeof(dqci));
    dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dqci.queueFamilyIndex = c->qfam;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    if (c->CreateDevice(c->phys, &dci, NULL, &c->dev) != VK_SUCCESS) return -8;
    c->GetDeviceQueue(c->dev, c->qfam, 0, &c->queue);

    VkDescriptorSetLayoutBinding bindings[5];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < 5; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 5;
    dslci.pBindings = bindings;
    if (c->CreateDescriptorSetLayout(c->dev, &dslci, NULL, &c->ds_layout) != VK_SUCCESS) return -9;

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkMatmulParams) };
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &c->ds_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (c->CreatePipelineLayout(c->dev, &plci, NULL, &c->pipe_layout) != VK_SUCCESS) return -11;

    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sizeof(awzeal_matmul_spv);
    smci.pCode = awzeal_matmul_spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (c->CreateShaderModule(c->dev, &smci, NULL, &sm) != VK_SUCCESS) return -12;

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = c->pipe_layout;
    VkResult pr = c->CreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &c->pipeline);
    c->DestroyShaderModule(c->dev, sm, NULL);
    if (pr != VK_SUCCESS) return -13;

    VkDescriptorPoolSize sizes[1] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (VK_WCACHE_SLOTS + 4u) * 5u },
    };
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = VK_WCACHE_SLOTS + 4u;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = sizes;
    if (c->CreateDescriptorPool(c->dev, &dpci, NULL, &c->ds_pool) != VK_SUCCESS) return -14;

    VkDescriptorSetAllocateInfo dsai;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = c->ds_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &c->ds_layout;
    if (c->AllocateDescriptorSets(c->dev, &dsai, &c->ds) != VK_SUCCESS) return -15;

    VkCommandPoolCreateInfo cmdpci;
    memset(&cmdpci, 0, sizeof(cmdpci));
    cmdpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cmdpci.queueFamilyIndex = c->qfam;
    if (c->CreateCommandPool(c->dev, &cmdpci, NULL, &c->cmd_pool) != VK_SUCCESS) return -16;

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = c->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (c->AllocateCommandBuffers(c->dev, &cbai, &c->cmd) != VK_SUCCESS) return -17;

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (c->CreateFence(c->dev, &fci, NULL, &c->fence) != VK_SUCCESS) return -18;
    c->buf_gen = 1;

    fprintf(stderr, "[awzeal-vulkan] initialized device=\"%s\" type=%u qfam=%u\n",
            c->device_name, c->device_type, c->qfam);
    return 0;
}

int awzeal_vulkan_init(bz_gpu_hooks_t *out_hooks, uint32_t gpu_permille) {
    if (!out_hooks) return -1;
    if (!g_vk_ready) {
        int rc = init_vulkan_context(&g_vk);
        if (rc != 0) return rc;
        g_vk_ready = 1;
    }
    g_vk.gpu_permille = (gpu_permille == 0u || gpu_permille > 1000u) ? 1000u : gpu_permille;
    memset(out_hooks, 0, sizeof(*out_hooks));
    out_hooks->ctx = &g_vk;
    out_hooks->split_rows = vk_split_rows;
    out_hooks->matmul_submit = vk_matmul_submit;
    out_hooks->matmul_sync = vk_matmul_sync;
    out_hooks->gpu_permille = g_vk.gpu_permille;
    out_hooks->gpu_chunk = 128u;
    out_hooks->matmul_subset = vk_matmul_subset;
    return 0;
}

const char *awzeal_vulkan_device_name(void) {
    return g_vk_ready ? g_vk.device_name : "";
}

void awzeal_vulkan_stats(uint64_t *uploads, uint64_t *bytes_mb, uint64_t *calls, uint64_t *subset_calls) {
    if (uploads) *uploads = g_vk.stat_uploads;
    if (bytes_mb) *bytes_mb = g_vk.stat_upload_bytes >> 20;
    if (calls) *calls = g_vk.stat_calls;
    if (subset_calls) *subset_calls = g_vk.stat_subset_calls;
}
