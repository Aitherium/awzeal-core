/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * awzeal_qwen4_vulkan.c -- Zero-SDK pure-C Vulkan 1.1+ MoE Compute backend (v2) for AitherZeal-35B.
 *
 * v2 architecture (closes the Vulkan vs CUDA launch/sync gap):
 * - GPU-side Q8_0 activation quantization (op=2): zero CPU quantize, zero host bounce for h_mid.
 * - Single-submit command buffer per MoE layer (1 vkQueueSubmit + 1 fence for all 7 stages:
 *   quant(x) -> routed gate+up+SwiGLU -> quant(mid_r) -> routed down -> shared gate+up+SwiGLU
 *   -> quant(mid_s) -> shared down+accum).
 * - Multi-layer Vulkan Command-Buffer Graph (`awzeal_vk_moe_forward_graph`): chains N (e.g. 40)
 *   full MoE layers into ONE VkCommandBuffer + ONE vkQueueSubmit (Vulkan's CUDA Graph equivalent).
 * - 32-byte push constants (zero uniform buffer writes), 4 rows/workgroup (128 threads),
 *   vectorized dot(unpack4xI8), Vulkan 1.1 subgroupAdd/subgroupMax, and HOST_CACHED readback.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vulkan/awzeal_qwen4_vulkan.h"
#include "vulkan/vk_min.h"
#include "vulkan/awzeal_moe_spv.h"

#ifndef VK_TRUE
#define VK_TRUE 1u
#endif
#ifndef VK_MAKE_VERSION
#define VK_MAKE_VERSION(maj, min, pat) ((((uint32_t)(maj)) << 22) | (((uint32_t)(min)) << 12) | ((uint32_t)(pat)))
#endif

#define VK_MOE_CACHE_SLOTS 512
#define VK_MOE_TOPK_MAX    32
#define VK_MOE_MAX_DSETS   256

typedef struct {
    uint32_t op;
    uint32_t w_type;
    uint32_t B;
    uint32_t top_k;
    uint32_t M;
    uint32_t K;
    uint32_t flags;
    uint32_t _pad;
} VkMoeParams;

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    size_t         size;
    void          *mapped;
    int            device_local;
} VkBuf;

typedef struct {
    const void *host_ptr;
    size_t      bytes;
    uint32_t    w_type;
    uint64_t    head_sig;
    uint64_t    tail_sig;
    VkBuf       gpu;
} VkWSlot;

/* Dynamic Vulkan 1.1 function pointers */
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
    PFN_vkGetInstanceProcAddr                    get_proc;
    PFN_vkCreateInstance                         CreateInstance;
    PFN_vkDestroyInstance                        DestroyInstance;
    PFN_vkEnumeratePhysicalDevices               EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties            GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties      GetPhysicalDeviceMemoryProperties;
    PFN_vkCreateDevice                           CreateDevice;
    PFN_vkDestroyDevice                          DestroyDevice;
    PFN_vkGetDeviceQueue                         GetDeviceQueue;
    PFN_vkCreateBuffer                           CreateBuffer;
    PFN_vkDestroyBuffer                          DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements            GetBufferMemoryRequirements;
    PFN_vkAllocateMemory                         AllocateMemory;
    PFN_vkFreeMemory                             FreeMemory;
    PFN_vkBindBufferMemory                       BindBufferMemory;
    PFN_vkMapMemory                              MapMemory;
    PFN_vkUnmapMemory                            UnmapMemory;
    PFN_vkCreateShaderModule                     CreateShaderModule;
    PFN_vkDestroyShaderModule                    DestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout              CreateDescriptorSetLayout;
    PFN_vkCreatePipelineLayout                   CreatePipelineLayout;
    PFN_vkCreateComputePipelines                 CreateComputePipelines;
    PFN_vkCreateDescriptorPool                   CreateDescriptorPool;
    PFN_vkAllocateDescriptorSets                 AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets                   UpdateDescriptorSets;
    PFN_vkCreateCommandPool                      CreateCommandPool;
    PFN_vkAllocateCommandBuffers                 AllocateCommandBuffers;
    PFN_vkResetCommandBuffer                     ResetCommandBuffer;
    PFN_vkBeginCommandBuffer                     BeginCommandBuffer;
    PFN_vkEndCommandBuffer                       EndCommandBuffer;
    PFN_vkCmdBindPipeline                        CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets                  CmdBindDescriptorSets;
    PFN_vkCmdPushConstants                       CmdPushConstants;
    PFN_vkCmdDispatch                            CmdDispatch;
    PFN_vkCmdCopyBuffer                          CmdCopyBuffer;
    PFN_vkCmdPipelineBarrier                     CmdPipelineBarrier;
    PFN_vkCreateFence                            CreateFence;
    PFN_vkResetFences                            ResetFences;
    PFN_vkWaitForFences                          WaitForFences;
    PFN_vkQueueSubmit                            QueueSubmit;

    VkInstance                       instance;
    VkPhysicalDevice                 phys;
    VkPhysicalDevicePropertiesMin    props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t                         q_family;
    VkDevice                         device;
    VkQueue                          queue;
    VkCommandPool                    cmd_pool;
    VkCommandBuffer                  cmd_buf;
    VkFence                          fence;
    VkShaderModule                   shader;
    VkDescriptorSetLayout            ds_layout;
    VkPipelineLayout                 pipe_layout;
    VkPipeline                       pipeline;
    VkDescriptorPool                 ds_pool;
    VkDescriptorSet                  dsets[VK_MOE_MAX_DSETS];

    /* Host-visible I/O buffers (small: 8 KiB each for batch=1) */
    VkBuf b_x_in;
    VkBuf b_y_out;
    VkBuf b_ids;
    VkBuf b_wts;
    VkBuf b_sh_ids;
    VkBuf b_sh_wts;

    /* Pure DEVICE_LOCAL VRAM intermediates (zero host round-trips!) */
    VkBuf b_act_d;
    VkBuf b_act_qs;
    VkBuf b_mid_r;
    VkBuf b_mid_d;
    VkBuf b_mid_qs;
    VkBuf b_mid_s;
    VkBuf b_sh_d;
    VkBuf b_sh_qs;

    VkBuf b_stage;
    VkBuf b_dummy;

    VkWSlot  wcache[VK_MOE_CACHE_SLOTS];
    uint32_t wcache_n;
    uint64_t n_dispatches;
    uint64_t n_cache_hits;
    uint64_t n_cache_misses;
    uint64_t n_uploaded_bytes;
    int      ready;
} VkMoeCtx;

static VkMoeCtx g_vk;

/* ── Vulkan memory & buffer helpers ── */

static int find_mem_type(uint32_t type_bits, VkFlags req_flags) {
    for (uint32_t i = 0; i < g_vk.mem_props.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (g_vk.mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
            return (int)i;
        }
    }
    return -1;
}

static void vk_buf_free(VkBuf *b) {
    if (!b || !g_vk.device) return;
    if (b->mapped && b->mem) g_vk.UnmapMemory(g_vk.device, b->mem);
    if (b->buf) g_vk.DestroyBuffer(g_vk.device, b->buf, NULL);
    if (b->mem) g_vk.FreeMemory(g_vk.device, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

/* host_mode: 0 = DEVICE_LOCAL only, 1 = HOST_VISIBLE|COHERENT (prefer DEVICE_LOCAL), 2 = HOST_VISIBLE|COHERENT|CACHED (readback) */
static int vk_buf_alloc(VkBuf *b, size_t size, VkFlags usage, int host_mode) {
    if (size < 64) size = 64;
    size = (size + 255u) & ~(size_t)255u;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = (VkDeviceSize)size;
    bci.usage       = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (g_vk.CreateBuffer(g_vk.device, &bci, NULL, &b->buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    g_vk.GetBufferMemoryRequirements(g_vk.device, b->buf, &req);

    int mt = -1;
    int is_dev = 0;
    if (host_mode == 2) {
        mt = find_mem_type(req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mt < 0) {
            mt = find_mem_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
    } else if (host_mode == 1) {
        mt = find_mem_type(req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt >= 0) is_dev = 1;
        if (mt < 0) {
            mt = find_mem_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
    } else {
        mt = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt >= 0) is_dev = 1;
        if (mt < 0) {
            mt = find_mem_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
    }
    if (mt < 0) {
        g_vk.DestroyBuffer(g_vk.device, b->buf, NULL);
        memset(b, 0, sizeof(*b));
        return -1;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = (uint32_t)mt;

    if (g_vk.AllocateMemory(g_vk.device, &mai, NULL, &b->mem) != VK_SUCCESS) {
        g_vk.DestroyBuffer(g_vk.device, b->buf, NULL);
        memset(b, 0, sizeof(*b));
        return -1;
    }
    if (g_vk.BindBufferMemory(g_vk.device, b->buf, b->mem, 0) != VK_SUCCESS) {
        vk_buf_free(b);
        return -1;
    }
    if (host_mode != 0) {
        if (g_vk.MapMemory(g_vk.device, b->mem, 0, (VkDeviceSize)size, 0, &b->mapped) != VK_SUCCESS) {
            vk_buf_free(b);
            return -1;
        }
    }
    b->size = size;
    b->device_local = is_dev;
    return 0;
}

static int vk_ensure_buf(VkBuf *b, size_t need, VkFlags usage, int host_mode) {
    if (b->buf && b->size >= need) return 0;
    vk_buf_free(b);
    return vk_buf_alloc(b, need, usage, host_mode);
}

static int vk_submit_and_wait(void) {
    g_vk.ResetFences(g_vk.device, 1, &g_vk.fence);
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &g_vk.cmd_buf;
    if (g_vk.QueueSubmit(g_vk.queue, 1, &si, g_vk.fence) != VK_SUCCESS) return -1;
    if (g_vk.WaitForFences(g_vk.device, 1, &g_vk.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
    return 0;
}

static int vk_upload_weight_buf(VkBuf *dst, const void *src, size_t bytes) {
    if (vk_buf_alloc(dst, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            1) == 0 && dst->device_local && dst->mapped) {
        memcpy(dst->mapped, src, bytes);
        g_vk.ResetCommandBuffer(g_vk.cmd_buf, 0);
        VkCommandBufferBeginInfo bi;
        memset(&bi, 0, sizeof(bi));
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (g_vk.BeginCommandBuffer(g_vk.cmd_buf, &bi) == VK_SUCCESS) {
            VkMemoryBarrier mb;
            memset(&mb, 0, sizeof(mb));
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
                VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &mb, 0, NULL, 0, NULL);
            g_vk.EndCommandBuffer(g_vk.cmd_buf);
            vk_submit_and_wait();
        }
        return 0;
    }
    vk_buf_free(dst);
    if (vk_buf_alloc(dst, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            0) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_stage, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) != 0) {
        vk_buf_free(dst);
        return -1;
    }
    memcpy(g_vk.b_stage.mapped, src, bytes);

    g_vk.ResetCommandBuffer(g_vk.cmd_buf, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (g_vk.BeginCommandBuffer(g_vk.cmd_buf, &bi) != VK_SUCCESS) return -1;

    VkBufferCopy reg = { 0, 0, (VkDeviceSize)bytes };
    g_vk.CmdCopyBuffer(g_vk.cmd_buf, g_vk.b_stage.buf, dst->buf, 1, &reg);

    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, NULL, 0, NULL);

    if (g_vk.EndCommandBuffer(g_vk.cmd_buf) != VK_SUCCESS) return -1;
    return vk_submit_and_wait();
}

static size_t weight_row_bytes(uint32_t w_type, int K) {
    if (w_type == AWZEAL_VK_TYPE_PTQ1_0) return ((size_t)K / 128u) * 28u;
    if (w_type == AWZEAL_VK_TYPE_PQ2_0)  return ((size_t)K / 128u) * 34u;
    if (w_type == AWZEAL_VK_TYPE_Q8_0)   return ((size_t)K / 32u)  * 34u;
    return 0;
}

static VkBuf *vk_get_cached_weight(const void *host_ptr, size_t bytes, uint32_t w_type) {
    uint64_t hsig = 0, tsig = 0;
    if (bytes >= 8) {
        memcpy(&hsig, host_ptr, 8);
        memcpy(&tsig, (const uint8_t *)host_ptr + bytes - 8, 8);
    }
    for (uint32_t i = 0; i < g_vk.wcache_n; i++) {
        VkWSlot *s = &g_vk.wcache[i];
        if (s->host_ptr == host_ptr && s->bytes == bytes && s->w_type == w_type &&
            s->head_sig == hsig && s->tail_sig == tsig) {
            g_vk.n_cache_hits++;
            return &s->gpu;
        }
    }
    uint32_t slot = g_vk.wcache_n;
    if (slot >= VK_MOE_CACHE_SLOTS) {
        slot = g_vk.n_cache_misses % VK_MOE_CACHE_SLOTS;
        vk_buf_free(&g_vk.wcache[slot].gpu);
    } else {
        g_vk.wcache_n++;
    }
    VkWSlot *s = &g_vk.wcache[slot];
    memset(s, 0, sizeof(*s));
    if (vk_upload_weight_buf(&s->gpu, host_ptr, bytes) != 0) return NULL;
    s->host_ptr = host_ptr;
    s->bytes    = bytes;
    s->w_type   = w_type;
    s->head_sig = hsig;
    s->tail_sig = tsig;
    g_vk.n_cache_misses++;
    g_vk.n_uploaded_bytes += bytes;
    return &s->gpu;
}

/* ── Initialization / teardown ── */

#define LOAD_VK(name) do { \
    g_vk.name = (PFN_vk##name)g_vk.get_proc(g_vk.instance, "vk" #name); \
    if (!g_vk.name) { fprintf(stderr, "[awzeal-vk-moe] missing vk%s\n", #name); return -1; } \
} while (0)

static int score_device(const VkPhysicalDevicePropertiesMin *p, const char *prefer) {
    if (prefer && prefer[0] && strcasestr(p->deviceName, prefer)) return 10000;
    switch (p->deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return 1000;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 500;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return 200;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            return 50;
        default:                                     return 10;
    }
}

int awzeal_vk_moe_init(void) {
    if (g_vk.ready) return 0;
    memset(&g_vk, 0, sizeof(g_vk));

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
        "libMoltenVK.dylib",
        NULL
    };
    for (int i = 0; libs[i] && !g_vk.so; i++) {
        g_vk.so = dlopen(libs[i], RTLD_NOW | RTLD_LOCAL);
    }
    if (!g_vk.so) {
        fprintf(stderr, "[awzeal-vk-moe] libvulkan.so.1 not found\n");
        return -1;
    }
    g_vk.get_proc = (PFN_vkGetInstanceProcAddr)dlsym(g_vk.so, "vkGetInstanceProcAddr");
    if (!g_vk.get_proc) return -1;

    g_vk.CreateInstance = (PFN_vkCreateInstance)g_vk.get_proc(NULL, "vkCreateInstance");
    if (!g_vk.CreateInstance) return -1;

    VkApplicationInfo ai;
    memset(&ai, 0, sizeof(ai));
    ai.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName   = "awzeal-qwen4-vulkan";
    ai.applicationVersion = 2;
    ai.pEngineName        = "awzeal";
    ai.engineVersion      = 2;
    ai.apiVersion         = VK_MAKE_VERSION(1, 1, 0);

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    if (g_vk.CreateInstance(&ici, NULL, &g_vk.instance) != VK_SUCCESS) return -1;

    LOAD_VK(DestroyInstance);
    LOAD_VK(EnumeratePhysicalDevices);
    LOAD_VK(GetPhysicalDeviceProperties);
    LOAD_VK(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_VK(GetPhysicalDeviceMemoryProperties);
    LOAD_VK(CreateDevice);
    LOAD_VK(DestroyDevice);
    LOAD_VK(GetDeviceQueue);
    LOAD_VK(CreateBuffer);
    LOAD_VK(DestroyBuffer);
    LOAD_VK(GetBufferMemoryRequirements);
    LOAD_VK(AllocateMemory);
    LOAD_VK(FreeMemory);
    LOAD_VK(BindBufferMemory);
    LOAD_VK(MapMemory);
    LOAD_VK(UnmapMemory);
    LOAD_VK(CreateShaderModule);
    LOAD_VK(DestroyShaderModule);
    LOAD_VK(CreateDescriptorSetLayout);
    LOAD_VK(CreatePipelineLayout);
    LOAD_VK(CreateComputePipelines);
    LOAD_VK(CreateDescriptorPool);
    LOAD_VK(AllocateDescriptorSets);
    LOAD_VK(UpdateDescriptorSets);
    LOAD_VK(CreateCommandPool);
    LOAD_VK(AllocateCommandBuffers);
    LOAD_VK(ResetCommandBuffer);
    LOAD_VK(BeginCommandBuffer);
    LOAD_VK(EndCommandBuffer);
    LOAD_VK(CmdBindPipeline);
    LOAD_VK(CmdBindDescriptorSets);
    LOAD_VK(CmdPushConstants);
    LOAD_VK(CmdDispatch);
    LOAD_VK(CmdCopyBuffer);
    LOAD_VK(CmdPipelineBarrier);
    LOAD_VK(CreateFence);
    LOAD_VK(ResetFences);
    LOAD_VK(WaitForFences);
    LOAD_VK(QueueSubmit);

    uint32_t dev_count = 0;
    if (g_vk.EnumeratePhysicalDevices(g_vk.instance, &dev_count, NULL) != VK_SUCCESS || dev_count == 0) return -1;
    if (dev_count > 16) dev_count = 16;
    VkPhysicalDevice devs[16];
    g_vk.EnumeratePhysicalDevices(g_vk.instance, &dev_count, devs);

    const char *prefer = getenv("AWZEAL_VK_DEVICE");
    int best_score = -1;
    uint32_t best_idx = 0;
    for (uint32_t i = 0; i < dev_count; i++) {
        VkPhysicalDevicePropertiesMin p;
        memset(&p, 0, sizeof(p));
        g_vk.GetPhysicalDeviceProperties(devs[i], &p);
        int sc = score_device(&p, prefer);
        if (sc > best_score) { best_score = sc; best_idx = i; g_vk.props = p; }
    }
    g_vk.phys = devs[best_idx];
    g_vk.GetPhysicalDeviceMemoryProperties(g_vk.phys, &g_vk.mem_props);

    uint32_t qf_count = 0;
    g_vk.GetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &qf_count, NULL);
    if (qf_count == 0) return -1;
    if (qf_count > 32) qf_count = 32;
    VkQueueFamilyProperties qfs[32];
    g_vk.GetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &qf_count, qfs);
    int found_qf = -1;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { found_qf = (int)i; break; }
    }
    if (found_qf < 0) return -1;
    g_vk.q_family = (uint32_t)found_qf;

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dqci;
    memset(&dqci, 0, sizeof(dqci));
    dqci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dqci.queueFamilyIndex = g_vk.q_family;
    dqci.queueCount       = 1;
    dqci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos    = &dqci;
    if (g_vk.CreateDevice(g_vk.phys, &dci, NULL, &g_vk.device) != VK_SUCCESS) return -1;
    g_vk.GetDeviceQueue(g_vk.device, g_vk.q_family, 0, &g_vk.queue);

    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sizeof(awzeal_moe_spv);
    smci.pCode    = awzeal_moe_spv;
    if (g_vk.CreateShaderModule(g_vk.device, &smci, NULL, &g_vk.shader) != VK_SUCCESS) return -1;

    /* 8 storage bindings (0..7) + 32-byte push constants */
    VkDescriptorSetLayoutBinding bindings[8];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < 8; i++) {
        bindings[i].binding         = i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 8;
    dslci.pBindings    = bindings;
    if (g_vk.CreateDescriptorSetLayout(g_vk.device, &dslci, NULL, &g_vk.ds_layout) != VK_SUCCESS) return -1;

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkMoeParams) };
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &g_vk.ds_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr;
    if (g_vk.CreatePipelineLayout(g_vk.device, &plci, NULL, &g_vk.pipe_layout) != VK_SUCCESS) return -1;

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = g_vk.shader;
    cpci.stage.pName  = "main";
    cpci.layout       = g_vk.pipe_layout;
    if (g_vk.CreateComputePipelines(g_vk.device, VK_NULL_HANDLE, 1, &cpci, NULL, &g_vk.pipeline) != VK_SUCCESS) return -1;

    VkDescriptorPoolSize pool_size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_MOE_MAX_DSETS * 8u };
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = VK_MOE_MAX_DSETS;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes    = &pool_size;
    if (g_vk.CreateDescriptorPool(g_vk.device, &dpci, NULL, &g_vk.ds_pool) != VK_SUCCESS) return -1;

    VkDescriptorSetLayout layouts[VK_MOE_MAX_DSETS];
    for (uint32_t i = 0; i < VK_MOE_MAX_DSETS; i++) layouts[i] = g_vk.ds_layout;
    VkDescriptorSetAllocateInfo dsai;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = g_vk.ds_pool;
    dsai.descriptorSetCount = VK_MOE_MAX_DSETS;
    dsai.pSetLayouts        = layouts;
    if (g_vk.AllocateDescriptorSets(g_vk.device, &dsai, g_vk.dsets) != VK_SUCCESS) return -1;

    VkCommandPoolCreateInfo cmdpci;
    memset(&cmdpci, 0, sizeof(cmdpci));
    cmdpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmdpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cmdpci.queueFamilyIndex = g_vk.q_family;
    if (g_vk.CreateCommandPool(g_vk.device, &cmdpci, NULL, &g_vk.cmd_pool) != VK_SUCCESS) return -1;

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = g_vk.cmd_pool;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (g_vk.AllocateCommandBuffers(g_vk.device, &cbai, &g_vk.cmd_buf) != VK_SUCCESS) return -1;

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (g_vk.CreateFence(g_vk.device, &fci, NULL, &g_vk.fence) != VK_SUCCESS) return -1;

    if (vk_buf_alloc(&g_vk.b_dummy, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -1;
    memset(g_vk.b_dummy.mapped, 0, 256);

    g_vk.ready = 1;
    return 0;
}

void awzeal_vk_moe_shutdown(void) {
    if (!g_vk.ready) return;
    for (uint32_t i = 0; i < g_vk.wcache_n; i++) vk_buf_free(&g_vk.wcache[i].gpu);
    vk_buf_free(&g_vk.b_x_in);
    vk_buf_free(&g_vk.b_y_out);
    vk_buf_free(&g_vk.b_ids);
    vk_buf_free(&g_vk.b_wts);
    vk_buf_free(&g_vk.b_sh_ids);
    vk_buf_free(&g_vk.b_sh_wts);
    vk_buf_free(&g_vk.b_act_d);
    vk_buf_free(&g_vk.b_act_qs);
    vk_buf_free(&g_vk.b_mid_r);
    vk_buf_free(&g_vk.b_mid_d);
    vk_buf_free(&g_vk.b_mid_qs);
    vk_buf_free(&g_vk.b_mid_s);
    vk_buf_free(&g_vk.b_sh_d);
    vk_buf_free(&g_vk.b_sh_qs);
    vk_buf_free(&g_vk.b_stage);
    vk_buf_free(&g_vk.b_dummy);
    if (g_vk.device) g_vk.DestroyDevice(g_vk.device, NULL);
    if (g_vk.instance) g_vk.DestroyInstance(g_vk.instance, NULL);
    if (g_vk.so) dlclose(g_vk.so);
    memset(&g_vk, 0, sizeof(g_vk));
}

const char *awzeal_vk_moe_device_name(void) {
    return g_vk.ready ? g_vk.props.deviceName : "";
}

void awzeal_vk_moe_stats(
    uint64_t *dispatches, uint64_t *cache_hits, uint64_t *cache_misses, uint64_t *uploaded_bytes
) {
    if (dispatches)     *dispatches     = g_vk.n_dispatches;
    if (cache_hits)     *cache_hits     = g_vk.n_cache_hits;
    if (cache_misses)   *cache_misses   = g_vk.n_cache_misses;
    if (uploaded_bytes) *uploaded_bytes = g_vk.n_uploaded_bytes;
}

/* ── Exact EMNLP 2026 Eq. 4 Top-K Softmax Router ── */

int awzeal_vk_moe_route_f32(
    const float   *x,
    const float   *w_router,
    const float   *w_sh_gate,
    int            B,
    int            H,
    int            n_exp,
    int            top_k,
    int            base_k,
    int            eq4_rescale,
    int32_t       *topk_ids,
    float         *topk_w,
    float         *sh_gate_out
) {
    if (!x || !w_router || !topk_ids || !topk_w || B <= 0 || H <= 0 || n_exp <= 0 ||
        top_k <= 0 || top_k > n_exp || top_k > VK_MOE_TOPK_MAX) {
        return -1;
    }
    if (base_k <= 0) base_k = 8;
    int sel_k = (eq4_rescale && top_k < base_k) ? base_k : top_k;
    if (sel_k > n_exp) sel_k = n_exp;
    if (sel_k > VK_MOE_TOPK_MAX) sel_k = VK_MOE_TOPK_MAX;

    float *probs = (float *)malloc((size_t)n_exp * sizeof(float));
    if (!probs) return -1;

    for (int b = 0; b < B; b++) {
        const float *xb = x + (size_t)b * (size_t)H;
        float mx = -1e30f;
        for (int e = 0; e < n_exp; e++) {
            const float *we = w_router + (size_t)e * (size_t)H;
            float acc = 0.0f;
            for (int i = 0; i < H; i++) acc += xb[i] * we[i];
            probs[e] = acc;
            if (acc > mx) mx = acc;
        }
        float sum = 0.0f;
        for (int e = 0; e < n_exp; e++) {
            float ex = expf(probs[e] - mx);
            probs[e] = ex;
            sum += ex;
        }
        float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        for (int e = 0; e < n_exp; e++) probs[e] *= inv_s;

        float   s_topw[VK_MOE_TOPK_MAX];
        int32_t s_topi[VK_MOE_TOPK_MAX];
        for (int k = 0; k < sel_k; k++) {
            float   bv = -2.0f;
            int32_t bi = 0;
            for (int e = 0; e < n_exp; e++) {
                float v = probs[e];
                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
            }
            s_topw[k] = bv;
            s_topi[k] = bi;
            probs[bi] = -4.0f;
        }

        int denom_k = (eq4_rescale && top_k != base_k) ? (base_k < sel_k ? base_k : sel_k) : top_k;
        if (denom_k > sel_k) denom_k = sel_k;
        float wsum = 0.0f;
        for (int k = 0; k < denom_k; k++) wsum += s_topw[k];
        float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;

        for (int k = 0; k < top_k; k++) {
            topk_ids[(size_t)b * (size_t)top_k + (size_t)k] = s_topi[k];
            topk_w[(size_t)b * (size_t)top_k + (size_t)k]   = s_topw[k] * inv;
        }
        if (w_sh_gate && sh_gate_out) {
            float acc = 0.0f;
            for (int i = 0; i < H; i++) acc += xb[i] * w_sh_gate[i];
            sh_gate_out[b] = 1.0f / (1.0f + expf(-acc));
        }
    }
    free(probs);
    return 0;
}

/* ── Command-buffer recording helpers (zero host stalls between stages!) ── */

static void vk_write_dset(
    VkDescriptorSet ds,
    VkBuffer wa, VkBuffer wb,
    VkBuffer act_d, VkBuffer act_qs,
    VkBuffer ids, VkBuffer wts,
    VkBuffer src_f32, VkBuffer out_buf
) {
    VkBuffer bufs[8] = {
        wa      ? wa      : g_vk.b_dummy.buf,
        wb      ? wb      : g_vk.b_dummy.buf,
        act_d   ? act_d   : g_vk.b_dummy.buf,
        act_qs  ? act_qs  : g_vk.b_dummy.buf,
        ids     ? ids     : g_vk.b_dummy.buf,
        wts     ? wts     : g_vk.b_dummy.buf,
        src_f32 ? src_f32 : g_vk.b_dummy.buf,
        out_buf ? out_buf : g_vk.b_dummy.buf
    };
    VkDescriptorBufferInfo dbis[8];
    VkWriteDescriptorSet writes[8];
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0; i < 8; i++) {
        dbis[i].buffer = bufs[i];
        dbis[i].offset = 0;
        dbis[i].range  = VK_WHOLE_SIZE;
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = ds;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &dbis[i];
    }
    g_vk.UpdateDescriptorSets(g_vk.device, 8, writes, 0, NULL);
}

static void vk_cmd_compute_barrier(void) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, NULL, 0, NULL);
}

static void vk_cmd_stage(VkDescriptorSet ds, const VkMoeParams *p, uint32_t gx, uint32_t gy, uint32_t gz) {
    g_vk.CmdBindDescriptorSets(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
        g_vk.pipe_layout, 0, 1, &ds, 0, NULL);
    g_vk.CmdPushConstants(g_vk.cmd_buf, g_vk.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*p), p);
    g_vk.CmdDispatch(g_vk.cmd_buf, gx, gy, gz);
    g_vk.n_dispatches++;
}

static int ensure_moe_scratch(int B, int H, int inter, int top_k, int sh_inter) {
    size_t n_slots   = (size_t)B * (size_t)top_k;
    size_t x_bytes   = (size_t)B * (size_t)H * sizeof(float);
    size_t ad_bytes  = (size_t)B * (size_t)(H >> 5) * sizeof(uint32_t);
    size_t aq_bytes  = (size_t)B * (size_t)H;
    size_t mr_bytes  = n_slots * (size_t)inter * sizeof(float);
    size_t md_bytes  = n_slots * (size_t)(inter >> 5) * sizeof(uint32_t);
    size_t mq_bytes  = n_slots * (size_t)inter;
    int    si        = sh_inter > 0 ? sh_inter : inter;
    size_t ms_bytes  = (size_t)B * (size_t)si * sizeof(float);
    size_t sd_bytes  = (size_t)B * (size_t)(si >> 5) * sizeof(uint32_t);
    size_t sq_bytes  = (size_t)B * (size_t)si;

    if (vk_ensure_buf(&g_vk.b_x_in,   x_bytes,                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_y_out,  x_bytes,                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 2) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_ids,    n_slots * sizeof(int32_t),   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_wts,    n_slots * sizeof(float),     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_sh_ids, (size_t)B * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_sh_wts, (size_t)B * sizeof(float),   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != 0) return -1;

    /* Pure DEVICE_LOCAL VRAM intermediates */
    if (vk_ensure_buf(&g_vk.b_act_d,  ad_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_act_qs, aq_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_mid_r,  mr_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_mid_d,  md_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_mid_qs, mq_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_mid_s,  ms_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_sh_d,   sd_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_sh_qs,  sq_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) return -1;
    return 0;
}

/* ── Single-submit MoE forward (routed only) ── */

int awzeal_vk_moe_forward(
    const float   *x,
    int            B,
    int            H,
    int            inter,
    int            n_exp,
    int            top_k,
    uint32_t       w_type,
    const int32_t *topk_ids,
    const float   *topk_w,
    const void    *w_gate_exps,
    const void    *w_up_exps,
    const void    *w_down_exps,
    float         *y_out,
    int            accumulate
) {
    if (!g_vk.ready && awzeal_vk_moe_init() != 0) return -1;
    if (!x || !topk_ids || !topk_w || !w_gate_exps || !w_up_exps || !w_down_exps || !y_out) return -1;
    if (B <= 0 || H <= 0 || inter <= 0 || n_exp <= 0 || top_k <= 0 || top_k > VK_MOE_TOPK_MAX) return -1;

    size_t gu_row_b = weight_row_bytes(w_type, H);
    size_t dn_row_b = weight_row_bytes(w_type, inter);
    if (gu_row_b == 0 || dn_row_b == 0) return -1;

    VkBuf *bg = vk_get_cached_weight(w_gate_exps, (size_t)n_exp * (size_t)inter * gu_row_b, w_type);
    VkBuf *bu = vk_get_cached_weight(w_up_exps,   (size_t)n_exp * (size_t)inter * gu_row_b, w_type);
    VkBuf *bd = vk_get_cached_weight(w_down_exps, (size_t)n_exp * (size_t)H     * dn_row_b, w_type);
    if (!bg || !bu || !bd) return -1;

    if (ensure_moe_scratch(B, H, inter, top_k, 0) != 0) return -1;

    size_t x_bytes = (size_t)B * (size_t)H * sizeof(float);
    size_t n_slots = (size_t)B * (size_t)top_k;
    memcpy(g_vk.b_x_in.mapped, x, x_bytes);
    memcpy(g_vk.b_ids.mapped, topk_ids, n_slots * sizeof(int32_t));
    memcpy(g_vk.b_wts.mapped, topk_w,   n_slots * sizeof(float));
    if (accumulate) memcpy(g_vk.b_y_out.mapped, y_out, x_bytes);

    vk_write_dset(g_vk.dsets[0], 0,       0,       g_vk.b_act_d.buf, g_vk.b_act_qs.buf, 0,              0,              g_vk.b_x_in.buf,  0);
    vk_write_dset(g_vk.dsets[1], bg->buf, bu->buf, g_vk.b_act_d.buf, g_vk.b_act_qs.buf, g_vk.b_ids.buf, g_vk.b_wts.buf, 0,                g_vk.b_mid_r.buf);
    vk_write_dset(g_vk.dsets[2], 0,       0,       g_vk.b_mid_d.buf, g_vk.b_mid_qs.buf, 0,              0,              g_vk.b_mid_r.buf, 0);
    vk_write_dset(g_vk.dsets[3], bd->buf, 0,       g_vk.b_mid_d.buf, g_vk.b_mid_qs.buf, g_vk.b_ids.buf, g_vk.b_wts.buf, 0,                g_vk.b_y_out.buf);

    g_vk.ResetCommandBuffer(g_vk.cmd_buf, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (g_vk.BeginCommandBuffer(g_vk.cmd_buf, &bi) != VK_SUCCESS) return -1;

    VkMemoryBarrier pre = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
        VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &pre, 0, NULL, 0, NULL);

    g_vk.CmdBindPipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipeline);

    VkMoeParams pqx = { 2u, 0u, 0u, 0u, (uint32_t)B, (uint32_t)H, 0u, 0u };
    vk_cmd_stage(g_vk.dsets[0], &pqx, ((uint32_t)(H >> 5) + 3u) >> 2u, (uint32_t)B, 1u);
    vk_cmd_compute_barrier();

    VkMoeParams pgu = { 0u, w_type, (uint32_t)B, (uint32_t)top_k, (uint32_t)inter, (uint32_t)H, 0u, 0u };
    vk_cmd_stage(g_vk.dsets[1], &pgu, ((uint32_t)inter + 3u) >> 2u, (uint32_t)top_k, (uint32_t)B);
    vk_cmd_compute_barrier();

    VkMoeParams pqm = { 2u, 0u, 0u, 0u, (uint32_t)n_slots, (uint32_t)inter, 0u, 0u };
    vk_cmd_stage(g_vk.dsets[2], &pqm, ((uint32_t)(inter >> 5) + 3u) >> 2u, (uint32_t)n_slots, 1u);
    vk_cmd_compute_barrier();

    VkMoeParams pdn = { 1u, w_type, (uint32_t)B, (uint32_t)top_k, (uint32_t)H, (uint32_t)inter, accumulate ? 1u : 0u, 0u };
    vk_cmd_stage(g_vk.dsets[3], &pdn, ((uint32_t)H + 3u) >> 2u, 1u, (uint32_t)B);

    VkMemoryBarrier post = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };
    g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &post, 0, NULL, 0, NULL);

    if (g_vk.EndCommandBuffer(g_vk.cmd_buf) != VK_SUCCESS) return -1;
    if (vk_submit_and_wait() != 0) return -1;

    memcpy(y_out, g_vk.b_y_out.mapped, x_bytes);
    return 0;
}

/* ── Single-submit full MoE layer (routed + shared in ONE vkQueueSubmit!) ── */

int awzeal_vk_moe_forward_with_shared(
    const float   *x,
    int            B,
    int            H,
    int            inter,
    int            n_exp,
    int            top_k,
    uint32_t       exp_w_type,
    const int32_t *topk_ids,
    const float   *topk_w,
    const void    *w_gate_exps,
    const void    *w_up_exps,
    const void    *w_down_exps,
    uint32_t       sh_w_type,
    int            sh_inter,
    const float   *sh_gate_scale,
    const void    *w_sh_gate,
    const void    *w_sh_up,
    const void    *w_sh_down,
    float         *y_out
) {
    if (!w_sh_gate || !w_sh_up || !w_sh_down || sh_inter <= 0) {
        return awzeal_vk_moe_forward(x, B, H, inter, n_exp, top_k, exp_w_type,
            topk_ids, topk_w, w_gate_exps, w_up_exps, w_down_exps, y_out, 0);
    }
    return awzeal_vk_moe_forward_graph(
        x, B, H, inter, n_exp, top_k, exp_w_type, topk_ids, topk_w,
        &w_gate_exps, &w_up_exps, &w_down_exps,
        sh_w_type, sh_inter, sh_gate_scale,
        &w_sh_gate, &w_sh_up, &w_sh_down,
        1, 1, y_out
    );
}

/* ── Multi-layer Vulkan Command-Buffer Graph (1 submit for N full MoE layers!) ── */

int awzeal_vk_moe_forward_graph(
    const float   *x,
    int            B,
    int            H,
    int            inter,
    int            n_exp,
    int            top_k,
    uint32_t       exp_w_type,
    const int32_t *topk_ids,
    const float   *topk_w,
    const void *const *w_gate_layers,
    const void *const *w_up_layers,
    const void *const *w_down_layers,
    uint32_t       sh_w_type,
    int            sh_inter,
    const float   *sh_gate_scale,
    const void *const *w_sh_gate_layers,
    const void *const *w_sh_up_layers,
    const void *const *w_sh_down_layers,
    int            n_weight_sets,
    int            n_layers,
    float         *y_out
) {
    if (!g_vk.ready && awzeal_vk_moe_init() != 0) return -1;
    if (!x || !topk_ids || !topk_w || !w_gate_layers || !w_up_layers || !w_down_layers || !y_out) return -1;
    if (B <= 0 || H <= 0 || inter <= 0 || n_exp <= 0 || top_k <= 0 || top_k > VK_MOE_TOPK_MAX ||
        n_weight_sets <= 0 || n_layers <= 0) return -1;

    int has_sh = (w_sh_gate_layers && w_sh_up_layers && w_sh_down_layers && sh_inter > 0);
    int sets_per_ws = has_sh ? 7 : 4;
    if (n_weight_sets * sets_per_ws > VK_MOE_MAX_DSETS) return -1;

    size_t gu_row_b  = weight_row_bytes(exp_w_type, H);
    size_t dn_row_b  = weight_row_bytes(exp_w_type, inter);
    size_t sgu_row_b = has_sh ? weight_row_bytes(sh_w_type, H) : 0;
    size_t sdn_row_b = has_sh ? weight_row_bytes(sh_w_type, sh_inter) : 0;
    if (gu_row_b == 0 || dn_row_b == 0 || (has_sh && (sgu_row_b == 0 || sdn_row_b == 0))) return -1;

    if (ensure_moe_scratch(B, H, inter, top_k, sh_inter) != 0) return -1;

    /* Ensure all weight sets are resident in GPU cache & prepare descriptor sets */
    for (int ws = 0; ws < n_weight_sets; ws++) {
        VkBuf *bg = vk_get_cached_weight(w_gate_layers[ws], (size_t)n_exp * (size_t)inter * gu_row_b, exp_w_type);
        VkBuf *bu = vk_get_cached_weight(w_up_layers[ws],   (size_t)n_exp * (size_t)inter * gu_row_b, exp_w_type);
        VkBuf *bd = vk_get_cached_weight(w_down_layers[ws], (size_t)n_exp * (size_t)H     * dn_row_b, exp_w_type);
        if (!bg || !bu || !bd) return -1;

        int base = ws * sets_per_ws;
        vk_write_dset(g_vk.dsets[base + 0], 0,       0,       g_vk.b_act_d.buf, g_vk.b_act_qs.buf, 0,              0,              g_vk.b_x_in.buf,  0);
        vk_write_dset(g_vk.dsets[base + 1], bg->buf, bu->buf, g_vk.b_act_d.buf, g_vk.b_act_qs.buf, g_vk.b_ids.buf, g_vk.b_wts.buf, 0,                g_vk.b_mid_r.buf);
        vk_write_dset(g_vk.dsets[base + 2], 0,       0,       g_vk.b_mid_d.buf, g_vk.b_mid_qs.buf, 0,              0,              g_vk.b_mid_r.buf, 0);
        vk_write_dset(g_vk.dsets[base + 3], bd->buf, 0,       g_vk.b_mid_d.buf, g_vk.b_mid_qs.buf, g_vk.b_ids.buf, g_vk.b_wts.buf, 0,                g_vk.b_y_out.buf);

        if (has_sh) {
            VkBuf *bsg = vk_get_cached_weight(w_sh_gate_layers[ws], (size_t)sh_inter * sgu_row_b, sh_w_type);
            VkBuf *bsu = vk_get_cached_weight(w_sh_up_layers[ws],   (size_t)sh_inter * sgu_row_b, sh_w_type);
            VkBuf *bsd = vk_get_cached_weight(w_sh_down_layers[ws], (size_t)H        * sdn_row_b, sh_w_type);
            if (!bsg || !bsu || !bsd) return -1;

            vk_write_dset(g_vk.dsets[base + 4], bsg->buf, bsu->buf, g_vk.b_act_d.buf, g_vk.b_act_qs.buf, g_vk.b_sh_ids.buf, g_vk.b_sh_wts.buf, 0,                g_vk.b_mid_s.buf);
            vk_write_dset(g_vk.dsets[base + 5], 0,        0,        g_vk.b_sh_d.buf,  g_vk.b_sh_qs.buf,  0,                 0,                 g_vk.b_mid_s.buf, 0);
            vk_write_dset(g_vk.dsets[base + 6], bsd->buf, 0,        g_vk.b_sh_d.buf,  g_vk.b_sh_qs.buf,  g_vk.b_sh_ids.buf, g_vk.b_sh_wts.buf, 0,                g_vk.b_y_out.buf);
        }
    }

    size_t x_bytes = (size_t)B * (size_t)H * sizeof(float);
    size_t n_slots = (size_t)B * (size_t)top_k;
    memcpy(g_vk.b_x_in.mapped, x, x_bytes);
    memcpy(g_vk.b_ids.mapped, topk_ids, n_slots * sizeof(int32_t));
    memcpy(g_vk.b_wts.mapped, topk_w,   n_slots * sizeof(float));
    if (has_sh) {
        int32_t *sh_ids = (int32_t *)g_vk.b_sh_ids.mapped;
        float   *sh_wts = (float   *)g_vk.b_sh_wts.mapped;
        for (int b = 0; b < B; b++) {
            sh_ids[b] = 0;
            sh_wts[b] = sh_gate_scale ? sh_gate_scale[b] : 1.0f;
        }
    }

    /* Record ALL layers into ONE VkCommandBuffer -> ONE vkQueueSubmit -> ONE fence wait! */
    g_vk.ResetCommandBuffer(g_vk.cmd_buf, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (g_vk.BeginCommandBuffer(g_vk.cmd_buf, &bi) != VK_SUCCESS) return -1;

    VkMemoryBarrier pre = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
        VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &pre, 0, NULL, 0, NULL);

    g_vk.CmdBindPipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipeline);

    VkMoeParams pqx  = { 2u, 0u,         0u,          0u,              (uint32_t)B,       (uint32_t)H,        0u, 0u };
    VkMoeParams pgu  = { 0u, exp_w_type, (uint32_t)B, (uint32_t)top_k, (uint32_t)inter,   (uint32_t)H,        0u, 0u };
    VkMoeParams pqmr = { 2u, 0u,         0u,          0u,              (uint32_t)n_slots, (uint32_t)inter,    0u, 0u };
    VkMoeParams pdn  = { 1u, exp_w_type, (uint32_t)B, (uint32_t)top_k, (uint32_t)H,       (uint32_t)inter,    0u, 0u };
    VkMoeParams psgu = { 0u, sh_w_type,  (uint32_t)B, 1u,              (uint32_t)sh_inter,(uint32_t)H,        0u, 0u };
    VkMoeParams pqms = { 2u, 0u,         0u,          0u,              (uint32_t)B,       (uint32_t)sh_inter, 0u, 0u };
    VkMoeParams psdn = { 1u, sh_w_type,  (uint32_t)B, 1u,              (uint32_t)H,       (uint32_t)sh_inter, 1u, 0u };

    uint32_t gx_qx  = ((uint32_t)(H >> 5) + 3u) >> 2u;
    uint32_t gx_gu  = ((uint32_t)inter + 3u) >> 2u;
    uint32_t gx_qmr = ((uint32_t)(inter >> 5) + 3u) >> 2u;
    uint32_t gx_dn  = ((uint32_t)H + 3u) >> 2u;
    uint32_t gx_sgu = has_sh ? (((uint32_t)sh_inter + 3u) >> 2u) : 0u;
    uint32_t gx_qms = has_sh ? (((uint32_t)(sh_inter >> 5) + 3u) >> 2u) : 0u;

    for (int l = 0; l < n_layers; l++) {
        int base = (l % n_weight_sets) * sets_per_ws;

        /* 1. GPU Q8_0 quantize input x (reused by BOTH routed + shared!) */
        vk_cmd_stage(g_vk.dsets[base + 0], &pqx, gx_qx, (uint32_t)B, 1u);
        vk_cmd_compute_barrier();

        /* 2. Routed + Shared Gate+Up+SwiGLU run concurrently off the same quantized x! */
        vk_cmd_stage(g_vk.dsets[base + 1], &pgu, gx_gu, (uint32_t)top_k, (uint32_t)B);
        if (has_sh) {
            vk_cmd_stage(g_vk.dsets[base + 4], &psgu, gx_sgu, 1u, (uint32_t)B);
        }
        vk_cmd_compute_barrier();

        /* 3. GPU Q8_0 quantize routed & shared SwiGLU intermediates concurrently! */
        vk_cmd_stage(g_vk.dsets[base + 2], &pqmr, gx_qmr, (uint32_t)n_slots, 1u);
        if (has_sh) {
            vk_cmd_stage(g_vk.dsets[base + 5], &pqms, gx_qms, (uint32_t)B, 1u);
        }
        vk_cmd_compute_barrier();

        /* 4. Routed weighted down -> b_y_out, then shared down += b_y_out */
        vk_cmd_stage(g_vk.dsets[base + 3], &pdn, gx_dn, 1u, (uint32_t)B);
        if (has_sh) {
            vk_cmd_compute_barrier();
            vk_cmd_stage(g_vk.dsets[base + 6], &psdn, gx_dn, 1u, (uint32_t)B);
        }
        if (l + 1 < n_layers) vk_cmd_compute_barrier();
    }

    VkMemoryBarrier post = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };
    g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &post, 0, NULL, 0, NULL);

    if (g_vk.EndCommandBuffer(g_vk.cmd_buf) != VK_SUCCESS) return -1;
    if (vk_submit_and_wait() != 0) return -1;

    memcpy(y_out, g_vk.b_y_out.mapped, x_bytes);
    return 0;
}

/* ============================================================================
 * Multi-dtype PLE / Engram table gather & dequantization (bit-exact CUDA parity)
 * Supports Q5_0 (6), Q5_1 (7), Q8_0 (8), IQ4_NL (20), BF16 (30), F16 (1), F32 (0).
 * ============================================================================ */

#pragma pack(push, 1)
typedef struct {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
} vk_block_q5_0;

typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
} vk_block_q5_1;

typedef struct {
    uint16_t d;
    int8_t   qs[32];
} vk_block_q8_0;

typedef struct {
    uint16_t d;
    uint8_t  qs[16];
} vk_block_iq4_nl;
#pragma pack(pop)

_Static_assert(sizeof(vk_block_q5_0)   == 22, "vk_block_q5_0 must be 22 B");
_Static_assert(sizeof(vk_block_q5_1)   == 24, "vk_block_q5_1 must be 24 B");
_Static_assert(sizeof(vk_block_q8_0)   == 34, "vk_block_q8_0 must be 34 B");
_Static_assert(sizeof(vk_block_iq4_nl) == 18, "vk_block_iq4_nl must be 18 B");

static const int8_t vk_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static int g_vk_ple_type = (int)AWZEAL_VK_TYPE_Q5_0;

static inline float vk_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            exp = 1u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline size_t vk_ple_row_bytes_impl(int ple_type) {
    switch (ple_type) {
        case (int)AWZEAL_VK_TYPE_Q5_0:   return 4u * sizeof(vk_block_q5_0);    /* 88 B  */
        case (int)AWZEAL_VK_TYPE_Q5_1:   return 4u * sizeof(vk_block_q5_1);    /* 96 B  */
        case (int)AWZEAL_VK_TYPE_Q8_0:   return 4u * sizeof(vk_block_q8_0);    /* 136 B */
        case (int)AWZEAL_VK_TYPE_IQ4_NL: return 4u * sizeof(vk_block_iq4_nl);  /* 72 B  */
        case (int)AWZEAL_VK_TYPE_BF16:   return (size_t)AWZEAL_VK_PLE_HDIM * sizeof(uint16_t); /* 256 B */
        case (int)AWZEAL_VK_TYPE_F16:    return (size_t)AWZEAL_VK_PLE_HDIM * sizeof(uint16_t); /* 256 B */
        case (int)AWZEAL_VK_TYPE_F32:    return (size_t)AWZEAL_VK_PLE_HDIM * sizeof(float);    /* 512 B */
        default:                         return 0u;
    }
}

static void vk_gather_ple_batch(
    const void    *ple_mmap,
    int            ple_type,
    const int32_t *row_ids_flat,
    int            B,
    float         *out_flat
) {
    const uint8_t *base = (const uint8_t *)ple_mmap;
    if (ple_type == (int)AWZEAL_VK_TYPE_BF16) {
        const size_t row_bytes = (size_t)AWZEAL_VK_PLE_HDIM * sizeof(uint16_t);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * AWZEAL_VK_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * AWZEAL_VK_PLE_DIM;
            for (int h = 0; h < AWZEAL_VK_PLE_HEADS; h++) {
                const uint8_t *src_bytes = base + (size_t)(uint32_t)rids[h] * row_bytes;
                float *dst = dst_b + (size_t)h * AWZEAL_VK_PLE_HDIM;
                for (int i = 0; i < AWZEAL_VK_PLE_HDIM; i++) {
                    uint16_t bf;
                    memcpy(&bf, src_bytes + (size_t)i * 2u, 2u);
                    uint32_t u = ((uint32_t)bf) << 16;
                    memcpy(&dst[i], &u, 4u);
                }
            }
        }
        return;
    }
    if (ple_type == (int)AWZEAL_VK_TYPE_Q8_0) {
        const size_t row_bytes = 4u * sizeof(vk_block_q8_0);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * AWZEAL_VK_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * AWZEAL_VK_PLE_DIM;
            for (int h = 0; h < AWZEAL_VK_PLE_HEADS; h++) {
                const vk_block_q8_0 *blks = (const vk_block_q8_0 *)(base + (size_t)(uint32_t)rids[h] * row_bytes);
                float *dst = dst_b + (size_t)h * AWZEAL_VK_PLE_HDIM;
                for (int bi = 0; bi < 4; bi++) {
                    float d = vk_fp16_to_f32(blks[bi].d);
                    for (int j = 0; j < 32; j++) {
                        dst[bi * 32 + j] = (float)blks[bi].qs[j] * d;
                    }
                }
            }
        }
        return;
    }
    if (ple_type == (int)AWZEAL_VK_TYPE_Q5_1) {
        const size_t row_bytes = 4u * sizeof(vk_block_q5_1);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * AWZEAL_VK_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * AWZEAL_VK_PLE_DIM;
            for (int h = 0; h < AWZEAL_VK_PLE_HEADS; h++) {
                const vk_block_q5_1 *blks = (const vk_block_q5_1 *)(base + (size_t)(uint32_t)rids[h] * row_bytes);
                float *dst = dst_b + (size_t)h * AWZEAL_VK_PLE_HDIM;
                for (int bi = 0; bi < 4; bi++) {
                    float d = vk_fp16_to_f32(blks[bi].d);
                    float m = vk_fp16_to_f32(blks[bi].m);
                    uint32_t qh;
                    memcpy(&qh, blks[bi].qh, 4u);
                    for (int j = 0; j < 16; j++) {
                        uint8_t xh0 = (uint8_t)(((qh >> (j +  0)) << 4) & 0x10u);
                        uint8_t xh1 = (uint8_t)(((qh >> (j + 12))     ) & 0x10u);
                        int32_t x0 = (int32_t)((blks[bi].qs[j] & 0x0Fu) | xh0);
                        int32_t x1 = (int32_t)((blks[bi].qs[j] >>   4)  | xh1);
                        dst[bi * 32 + j +  0] = (float)x0 * d + m;
                        dst[bi * 32 + j + 16] = (float)x1 * d + m;
                    }
                }
            }
        }
        return;
    }
    if (ple_type == (int)AWZEAL_VK_TYPE_IQ4_NL) {
        const size_t row_bytes = 4u * sizeof(vk_block_iq4_nl);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * AWZEAL_VK_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * AWZEAL_VK_PLE_DIM;
            for (int h = 0; h < AWZEAL_VK_PLE_HEADS; h++) {
                const vk_block_iq4_nl *blks = (const vk_block_iq4_nl *)(base + (size_t)(uint32_t)rids[h] * row_bytes);
                float *dst = dst_b + (size_t)h * AWZEAL_VK_PLE_HDIM;
                for (int bi = 0; bi < 4; bi++) {
                    float d = vk_fp16_to_f32(blks[bi].d);
                    for (int j = 0; j < 16; j++) {
                        dst[bi * 32 + j +  0] = (float)vk_kvalues_iq4nl[blks[bi].qs[j] & 0x0Fu] * d;
                        dst[bi * 32 + j + 16] = (float)vk_kvalues_iq4nl[blks[bi].qs[j] >>   4]  * d;
                    }
                }
            }
        }
        return;
    }
    if (ple_type == (int)AWZEAL_VK_TYPE_F16) {
        const size_t row_bytes = (size_t)AWZEAL_VK_PLE_HDIM * sizeof(uint16_t);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * AWZEAL_VK_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * AWZEAL_VK_PLE_DIM;
            for (int h = 0; h < AWZEAL_VK_PLE_HEADS; h++) {
                const uint8_t *src_bytes = base + (size_t)(uint32_t)rids[h] * row_bytes;
                float *dst = dst_b + (size_t)h * AWZEAL_VK_PLE_HDIM;
                for (int i = 0; i < AWZEAL_VK_PLE_HDIM; i++) {
                    uint16_t fp;
                    memcpy(&fp, src_bytes + (size_t)i * 2u, 2u);
                    dst[i] = vk_fp16_to_f32(fp);
                }
            }
        }
        return;
    }
    if (ple_type == (int)AWZEAL_VK_TYPE_F32) {
        const size_t row_bytes = (size_t)AWZEAL_VK_PLE_HDIM * sizeof(float);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * AWZEAL_VK_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * AWZEAL_VK_PLE_DIM;
            for (int h = 0; h < AWZEAL_VK_PLE_HEADS; h++) {
                memcpy(dst_b + (size_t)h * AWZEAL_VK_PLE_HDIM,
                       base + (size_t)(uint32_t)rids[h] * row_bytes,
                       row_bytes);
            }
        }
        return;
    }
    /* Default: GGML_Q5_0 (bit-identical to CUDA awzeal_qwen4_v2.cu) */
    const size_t row_bytes = 4u * sizeof(vk_block_q5_0);
    for (int b = 0; b < B; b++) {
        const int32_t *rids = row_ids_flat + (size_t)b * AWZEAL_VK_PLE_HEADS;
        float *dst_b = out_flat + (size_t)b * AWZEAL_VK_PLE_DIM;
        for (int h = 0; h < AWZEAL_VK_PLE_HEADS; h++) {
            const vk_block_q5_0 *blks = (const vk_block_q5_0 *)(base + (size_t)(uint32_t)rids[h] * row_bytes);
            float *dst = dst_b + (size_t)h * AWZEAL_VK_PLE_HDIM;
            for (int bi = 0; bi < 4; bi++) {
                float d = vk_fp16_to_f32(blks[bi].d);
                uint32_t qh;
                memcpy(&qh, blks[bi].qh, 4u);
                for (int j = 0; j < 16; j++) {
                    uint8_t xh0 = (uint8_t)(((qh >> (j +  0)) << 4) & 0x10u);
                    uint8_t xh1 = (uint8_t)(((qh >> (j + 12))     ) & 0x10u);
                    int32_t x0 = (int32_t)((blks[bi].qs[j] & 0x0Fu) | xh0) - 16;
                    int32_t x1 = (int32_t)((blks[bi].qs[j] >>   4)  | xh1) - 16;
                    dst[bi * 32 + j +  0] = (float)x0 * d;
                    dst[bi * 32 + j + 16] = (float)x1 * d;
                }
            }
        }
    }
}

int q4_set_ple_type(void *handle, int ple_type) {
    (void)handle;
    if (vk_ple_row_bytes_impl(ple_type) == 0u) return -1;
    g_vk_ple_type = ple_type;
    return 0;
}

int q4_get_ple_type(void *handle) {
    (void)handle;
    return g_vk_ple_type;
}

size_t q4_ple_row_bytes(int ple_type) {
    return vk_ple_row_bytes_impl(ple_type);
}

int q4_dequant_ple_test(const void *ple_mmap, int ple_type, const int32_t *row_ids_flat, int B, float *out_flat) {
    if (!ple_mmap || !row_ids_flat || !out_flat || B <= 0) return -1;
    if (vk_ple_row_bytes_impl(ple_type) == 0u) return -2;
    vk_gather_ple_batch(ple_mmap, ple_type, row_ids_flat, B, out_flat);
    return 0;
}

int awzeal_vk_ple_gather_batch(const void *ple_mmap, int ple_type, const int32_t *row_ids_flat, int B, float *out_flat) {
    int eff_type = (ple_type < 0) ? g_vk_ple_type : ple_type;
    return q4_dequant_ple_test(ple_mmap, eff_type, row_ids_flat, B, out_flat);
}
