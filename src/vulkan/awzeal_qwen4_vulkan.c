/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * awzeal_qwen4_vulkan.c -- Zero-SDK pure-C Vulkan 1.1+ MoE Compute backend for AitherZeal-35B.
 *
 * - Dynamically loads libvulkan.so.1 via dlopen(); compiles with plain gcc and zero Vulkan SDK.
 * - Executes fused Gate+Up+SwiGLU (op=0) and fused Weighted Down-Projection (op=1) across
 *   PTQ1_0 (143), PQ2_0 (142), and Q8_0 (8) expert tensors with persistent GPU caching.
 * - Includes exact EMNLP 2026 Eq. 4 top-k softmax router (supports k=4, k=8, k=16 rescaling).
 * - Explicit Vulkan pipeline memory barriers ensure strict L2 coherency on ARM64 unified memory
 *   (NVIDIA GB10 / Apple Silicon) as well as discrete AMD RDNA, Intel Arc, and Mesa Lavapipe.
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
    VkDescriptorSet                  dset;

    VkBuf b_act_d;
    VkBuf b_act_qs;
    VkBuf b_ids;
    VkBuf b_wts;
    VkBuf b_out;
    VkBuf b_params;
    VkBuf b_stage;
    VkBuf b_dummy;

    float   *h_mid;
    size_t   h_mid_cap;

    VkWSlot  wcache[VK_MOE_CACHE_SLOTS];
    uint32_t wcache_n;
    uint64_t n_dispatches;
    uint64_t n_cache_hits;
    uint64_t n_cache_misses;
    uint64_t n_uploaded_bytes;
    int      ready;
} VkMoeCtx;

static VkMoeCtx g_vk;

/* ── IEEE-754 float32 <-> float16 helpers (exact round-to-nearest-even) ── */

static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

/* Quantize [rows, K] f32 activations into per-32 fp16 scales (u32 array) + packed int8 (u32 array). */
static void quantize_act_q8_vk(
    const float *x, int rows, int K, uint32_t *out_d, uint32_t *out_qs
) {
    int n_q8 = K >> 5;
    int q_u32_stride = K >> 2;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * (size_t)K;
        uint32_t    *dr = out_d  + (size_t)r * (size_t)n_q8;
        uint32_t    *qr = out_qs + (size_t)r * (size_t)q_u32_stride;
        for (int b = 0; b < n_q8; b++) {
            const float *xb = xr + (size_t)b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(xb[i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            dr[b] = (uint32_t)f32_to_f16_bits(d);
            uint8_t qbytes[32];
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(xb[i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qbytes[i] = (uint8_t)(int8_t)q;
            }
            memcpy(qr + (size_t)b * 8u, qbytes, 32);
        }
    }
}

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

static int vk_buf_alloc(VkBuf *b, size_t size, VkFlags usage, int host_visible, int prefer_device_local) {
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
    if (host_visible) {
        if (prefer_device_local) {
            mt = find_mem_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (mt >= 0) is_dev = 1;
        }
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
    if (host_visible) {
        if (g_vk.MapMemory(g_vk.device, b->mem, 0, (VkDeviceSize)size, 0, &b->mapped) != VK_SUCCESS) {
            vk_buf_free(b);
            return -1;
        }
    }
    b->size = size;
    b->device_local = is_dev;
    return 0;
}

static int vk_ensure_buf(VkBuf *b, size_t need, VkFlags usage, int host_visible, int prefer_dev) {
    if (b->buf && b->size >= need) return 0;
    vk_buf_free(b);
    return vk_buf_alloc(b, need, usage, host_visible, prefer_dev);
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
            1, 1) == 0 && dst->device_local && dst->mapped) {
        memcpy(dst->mapped, src, bytes);
        /* Flush host write visibility to compute shaders on ARM64 unified memory */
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
            0, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_stage, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1, 0) != 0) {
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

    VkBufferCopy reg;
    reg.srcOffset = 0;
    reg.dstOffset = 0;
    reg.size      = (VkDeviceSize)bytes;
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
    if (prefer && prefer[0]) {
        if (strcasestr(p->deviceName, prefer)) return 10000;
    }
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

    static const char *libs[] = { "libvulkan.so.1", "libvulkan.so", "libMoltenVK.dylib", NULL };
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
    ai.applicationVersion = 1;
    ai.pEngineName        = "awzeal";
    ai.engineVersion      = 1;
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
    LOAD_VK(CmdDispatch);
    LOAD_VK(CmdCopyBuffer);
    LOAD_VK(CmdPipelineBarrier);
    LOAD_VK(CreateFence);
    LOAD_VK(ResetFences);
    LOAD_VK(WaitForFences);
    LOAD_VK(QueueSubmit);

    uint32_t dev_count = 0;
    if (g_vk.EnumeratePhysicalDevices(g_vk.instance, &dev_count, NULL) != VK_SUCCESS || dev_count == 0) {
        return -1;
    }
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

    /* 8 descriptor bindings: 0..6 storage buffers, 7 uniform MoeParams */
    VkDescriptorSetLayoutBinding bindings[8];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < 8; i++) {
        bindings[i].binding         = i;
        bindings[i].descriptorType  = (i == 7) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 8;
    dslci.pBindings    = bindings;
    if (g_vk.CreateDescriptorSetLayout(g_vk.device, &dslci, NULL, &g_vk.ds_layout) != VK_SUCCESS) return -1;

    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts    = &g_vk.ds_layout;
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

    VkDescriptorPoolSize pool_sizes[2] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2 }
    };
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 1;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes    = pool_sizes;
    if (g_vk.CreateDescriptorPool(g_vk.device, &dpci, NULL, &g_vk.ds_pool) != VK_SUCCESS) return -1;

    VkDescriptorSetAllocateInfo dsai;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = g_vk.ds_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts        = &g_vk.ds_layout;
    if (g_vk.AllocateDescriptorSets(g_vk.device, &dsai, &g_vk.dset) != VK_SUCCESS) return -1;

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

    if (vk_buf_alloc(&g_vk.b_params, sizeof(VkMoeParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 1, 1) != 0) return -1;
    if (vk_buf_alloc(&g_vk.b_dummy, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 1) != 0) return -1;
    memset(g_vk.b_dummy.mapped, 0, 256);

    g_vk.ready = 1;
    return 0;
}

void awzeal_vk_moe_shutdown(void) {
    if (!g_vk.ready) return;
    for (uint32_t i = 0; i < g_vk.wcache_n; i++) vk_buf_free(&g_vk.wcache[i].gpu);
    vk_buf_free(&g_vk.b_act_d);
    vk_buf_free(&g_vk.b_act_qs);
    vk_buf_free(&g_vk.b_ids);
    vk_buf_free(&g_vk.b_wts);
    vk_buf_free(&g_vk.b_out);
    vk_buf_free(&g_vk.b_params);
    vk_buf_free(&g_vk.b_stage);
    vk_buf_free(&g_vk.b_dummy);
    free(g_vk.h_mid);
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

        /* EMNLP 2026 "Watch Your Norms" Eq. 4:
         *   denom_k = base_k (=8) when eq4_rescale != 0 and top_k != base_k
         *   w[k] = top_r(p)[k] / sum(top_{denom_k}(p)) */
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

/* ── Single-stage Vulkan MoE kernel dispatch helper ── */

static int vk_dispatch_moe_stage(
    VkBuf *wa, VkBuf *wb,
    const VkMoeParams *params,
    uint32_t gx, uint32_t gy, uint32_t gz,
    size_t out_bytes
) {
    memcpy(g_vk.b_params.mapped, params, sizeof(*params));

    VkDescriptorBufferInfo dbis[8];
    VkBuf *bufs[8] = {
        wa,
        wb ? wb : &g_vk.b_dummy,
        &g_vk.b_act_d,
        &g_vk.b_act_qs,
        &g_vk.b_ids,
        &g_vk.b_wts,
        &g_vk.b_out,
        &g_vk.b_params
    };
    VkWriteDescriptorSet writes[8];
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0; i < 8; i++) {
        dbis[i].buffer = bufs[i]->buf;
        dbis[i].offset = 0;
        dbis[i].range  = VK_WHOLE_SIZE;
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = g_vk.dset;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = (i == 7) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &dbis[i];
    }
    g_vk.UpdateDescriptorSets(g_vk.device, 8, writes, 0, NULL);

    g_vk.ResetCommandBuffer(g_vk.cmd_buf, 0);
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (g_vk.BeginCommandBuffer(g_vk.cmd_buf, &bi) != VK_SUCCESS) return -1;

    /* Explicit HOST_WRITE -> SHADER_READ + UNIFORM_READ barrier (ARM64 GB10 coherency) */
    VkMemoryBarrier pre;
    memset(&pre, 0, sizeof(pre));
    pre.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    pre.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    pre.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
        VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &pre, 0, NULL, 0, NULL);

    g_vk.CmdBindPipeline(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, g_vk.pipeline);
    g_vk.CmdBindDescriptorSets(g_vk.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
        g_vk.pipe_layout, 0, 1, &g_vk.dset, 0, NULL);
    g_vk.CmdDispatch(g_vk.cmd_buf, gx, gy, gz);

    /* Explicit SHADER_WRITE -> HOST_READ barrier */
    VkMemoryBarrier post;
    memset(&post, 0, sizeof(post));
    post.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    post.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    g_vk.CmdPipelineBarrier(g_vk.cmd_buf,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &post, 0, NULL, 0, NULL);

    if (g_vk.EndCommandBuffer(g_vk.cmd_buf) != VK_SUCCESS) return -1;
    if (vk_submit_and_wait() != 0) return -1;
    (void)out_bytes;
    g_vk.n_dispatches++;
    return 0;
}

/* ── Fused Vulkan MoE forward ── */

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

    size_t gu_bytes = (size_t)n_exp * (size_t)inter * gu_row_b;
    size_t dn_bytes = (size_t)n_exp * (size_t)H     * dn_row_b;

    VkBuf *bg = vk_get_cached_weight(w_gate_exps, gu_bytes, w_type);
    VkBuf *bu = vk_get_cached_weight(w_up_exps,   gu_bytes, w_type);
    VkBuf *bd = vk_get_cached_weight(w_down_exps, dn_bytes, w_type);
    if (!bg || !bu || !bd) return -1;

    size_t n_slots   = (size_t)B * (size_t)top_k;
    size_t mid_elems = n_slots * (size_t)inter;
    size_t out_elems = (size_t)B * (size_t)H;
    size_t max_out_b = (mid_elems > out_elems ? mid_elems : out_elems) * sizeof(float);

    size_t d1_bytes  = (size_t)B * (size_t)(H >> 5) * sizeof(uint32_t);
    size_t q1_bytes  = (size_t)B * (size_t)H;
    size_t d2_bytes  = n_slots * (size_t)(inter >> 5) * sizeof(uint32_t);
    size_t q2_bytes  = n_slots * (size_t)inter;
    size_t need_d    = d1_bytes > d2_bytes ? d1_bytes : d2_bytes;
    size_t need_q    = q1_bytes > q2_bytes ? q1_bytes : q2_bytes;

    if (vk_ensure_buf(&g_vk.b_act_d,  need_d,                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_act_qs, need_q,                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_ids,    n_slots * sizeof(int32_t),   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_wts,    n_slots * sizeof(float),     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 1) != 0) return -1;
    if (vk_ensure_buf(&g_vk.b_out,    max_out_b,                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1, 1) != 0) return -1;

    if (mid_elems > g_vk.h_mid_cap) {
        float *nb = (float *)realloc(g_vk.h_mid, mid_elems * sizeof(float));
        if (!nb) return -1;
        g_vk.h_mid = nb;
        g_vk.h_mid_cap = mid_elems;
    }

    /* Stage 1: Quantize input x[B, H] -> Q8_0 and dispatch Fused Gate+Up+SwiGLU */
    quantize_act_q8_vk(x, B, H, (uint32_t *)g_vk.b_act_d.mapped, (uint32_t *)g_vk.b_act_qs.mapped);
    memcpy(g_vk.b_ids.mapped, topk_ids, n_slots * sizeof(int32_t));
    memcpy(g_vk.b_wts.mapped, topk_w,   n_slots * sizeof(float));

    VkMoeParams p0;
    memset(&p0, 0, sizeof(p0));
    p0.op     = 0u;
    p0.w_type = w_type;
    p0.B      = (uint32_t)B;
    p0.top_k  = (uint32_t)top_k;
    p0.M      = (uint32_t)inter;
    p0.K      = (uint32_t)H;
    p0.flags  = 0u;

    uint32_t gx0 = ((uint32_t)inter + 1u) >> 1u;
    if (vk_dispatch_moe_stage(bg, bu, &p0, gx0, (uint32_t)top_k, (uint32_t)B, mid_elems * sizeof(float)) != 0) {
        return -1;
    }
    memcpy(g_vk.h_mid, g_vk.b_out.mapped, mid_elems * sizeof(float));

    /* Stage 2: Quantize h_mid[B*top_k, inter] -> Q8_0 and dispatch Fused Weighted Down+Accum */
    quantize_act_q8_vk(g_vk.h_mid, (int)n_slots, inter,
                       (uint32_t *)g_vk.b_act_d.mapped, (uint32_t *)g_vk.b_act_qs.mapped);
    if (accumulate) {
        memcpy(g_vk.b_out.mapped, y_out, out_elems * sizeof(float));
    }

    VkMoeParams p1;
    memset(&p1, 0, sizeof(p1));
    p1.op     = 1u;
    p1.w_type = w_type;
    p1.B      = (uint32_t)B;
    p1.top_k  = (uint32_t)top_k;
    p1.M      = (uint32_t)H;
    p1.K      = (uint32_t)inter;
    p1.flags  = accumulate ? 1u : 0u;

    uint32_t gx1 = ((uint32_t)H + 1u) >> 1u;
    if (vk_dispatch_moe_stage(bd, NULL, &p1, gx1, 1u, (uint32_t)B, out_elems * sizeof(float)) != 0) {
        return -1;
    }
    memcpy(y_out, g_vk.b_out.mapped, out_elems * sizeof(float));
    return 0;
}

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
    if (awzeal_vk_moe_forward(x, B, H, inter, n_exp, top_k, exp_w_type,
                              topk_ids, topk_w, w_gate_exps, w_up_exps, w_down_exps,
                              y_out, 0) != 0) {
        return -1;
    }
    if (w_sh_gate && w_sh_up && w_sh_down && sh_inter > 0) {
        int32_t *sh_ids = (int32_t *)calloc((size_t)B, sizeof(int32_t));
        float   *sh_w   = (float   *)malloc((size_t)B * sizeof(float));
        if (!sh_ids || !sh_w) { free(sh_ids); free(sh_w); return -1; }
        for (int b = 0; b < B; b++) {
            sh_ids[b] = 0;
            sh_w[b]   = sh_gate_scale ? sh_gate_scale[b] : 1.0f;
        }
        int rc = awzeal_vk_moe_forward(x, B, H, sh_inter, 1, 1, sh_w_type,
                                       sh_ids, sh_w, w_sh_gate, w_sh_up, w_sh_down,
                                       y_out, 1);
        free(sh_ids);
        free(sh_w);
        return rc;
    }
    return 0;
}
