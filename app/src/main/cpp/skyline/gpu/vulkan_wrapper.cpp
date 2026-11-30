// SPDX-License-Identifier: MPL-2.0
#include "vulkan_wrapper.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

namespace skyline::gpu::diagnostics {
    namespace {
        using Counter = std::atomic<uint64_t>;
        using Clock = std::chrono::steady_clock;
        PFN_vkGetInstanceProcAddr realGipa{};
        std::atomic<PFN_vkGetDeviceProcAddr> realGdpa{};
        std::string reportFile;
        Counter draws{}, indexed{}, dispatches{}, barriers{}, imageBarriers{}, bufferBarriers{},
            passes{}, copies{}, blits{}, submissions{}, presents{}, submitNs{}, presentNs{},
            graphicsPipelines{}, computePipelines{}, pipelineNs{}, allocations{}, allocatedBytes{};
        uint64_t Take(Counter &counter) { return counter.exchange(0, std::memory_order_relaxed); }
        void Add(Counter &counter, uint64_t n = 1) { counter.fetch_add(n, std::memory_order_relaxed); }
        uint64_t Elapsed(Clock::time_point start) {
            return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
        }

#define VOID_HOOK(name, params, args, body) \
        std::atomic<PFN_##name> real_##name{}; \
        VKAPI_ATTR void VKAPI_CALL Hook_##name params { body; real_##name.load(std::memory_order_relaxed) args; }

        VOID_HOOK(vkCmdDraw, (VkCommandBuffer c, uint32_t v, uint32_t i, uint32_t fv, uint32_t fi),
            (c,v,i,fv,fi), Add(draws))
        VOID_HOOK(vkCmdDrawIndexed, (VkCommandBuffer c, uint32_t n, uint32_t i, uint32_t f, int32_t v, uint32_t fi),
            (c,n,i,f,v,fi), Add(indexed))
        VOID_HOOK(vkCmdDrawIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t stride),
            (c,b,o,n,stride), Add(draws,n))
        VOID_HOOK(vkCmdDrawIndexedIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t stride),
            (c,b,o,n,stride), Add(indexed,n))
        VOID_HOOK(vkCmdDispatch, (VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z),
            (c,x,y,z), Add(dispatches))
        VOID_HOOK(vkCmdDispatchIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o),
            (c,b,o), Add(dispatches))
        VOID_HOOK(vkCmdBeginRenderPass, (VkCommandBuffer c, const VkRenderPassBeginInfo *p, VkSubpassContents s),
            (c,p,s), Add(passes))
        VOID_HOOK(vkCmdPipelineBarrier, (VkCommandBuffer c, VkPipelineStageFlags src, VkPipelineStageFlags dst,
            VkDependencyFlags f, uint32_t mc, const VkMemoryBarrier *m, uint32_t bc, const VkBufferMemoryBarrier *b,
            uint32_t ic, const VkImageMemoryBarrier *i),
            (c,src,dst,f,mc,m,bc,b,ic,i), Add(barriers); Add(imageBarriers,ic); Add(bufferBarriers,bc))
        VOID_HOOK(vkCmdCopyImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl,
            uint32_t n, const VkImageCopy *r), (c,a,al,b,bl,n,r), Add(copies))
        VOID_HOOK(vkCmdBlitImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl,
            uint32_t n, const VkImageBlit *r, VkFilter f), (c,a,al,b,bl,n,r,f), Add(blits))
#undef VOID_HOOK

        std::atomic<PFN_vkQueueSubmit> real_vkQueueSubmit{};
        VKAPI_ATTR VkResult VKAPI_CALL Hook_vkQueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *i, VkFence f) {
            auto start = Clock::now();
            auto result = real_vkQueueSubmit.load(std::memory_order_relaxed)(q,n,i,f);
            Add(submissions,n); Add(submitNs,Elapsed(start)); return result;
        }
        std::atomic<PFN_vkQueuePresentKHR> real_vkQueuePresentKHR{};
        VKAPI_ATTR VkResult VKAPI_CALL Hook_vkQueuePresentKHR(VkQueue q, const VkPresentInfoKHR *i) {
            auto start = Clock::now();
            auto result = real_vkQueuePresentKHR.load(std::memory_order_relaxed)(q,i);
            Add(presents); Add(presentNs,Elapsed(start)); return result;
        }
        std::atomic<PFN_vkCreateGraphicsPipelines> real_vkCreateGraphicsPipelines{};
        VKAPI_ATTR VkResult VKAPI_CALL Hook_vkCreateGraphicsPipelines(VkDevice d, VkPipelineCache cache, uint32_t n,
            const VkGraphicsPipelineCreateInfo *i, const VkAllocationCallbacks *a, VkPipeline *p) {
            auto start = Clock::now();
            auto result = real_vkCreateGraphicsPipelines.load(std::memory_order_relaxed)(d,cache,n,i,a,p);
            Add(graphicsPipelines,n); Add(pipelineNs,Elapsed(start)); return result;
        }
        std::atomic<PFN_vkCreateComputePipelines> real_vkCreateComputePipelines{};
        VKAPI_ATTR VkResult VKAPI_CALL Hook_vkCreateComputePipelines(VkDevice d, VkPipelineCache cache, uint32_t n,
            const VkComputePipelineCreateInfo *i, const VkAllocationCallbacks *a, VkPipeline *p) {
            auto start = Clock::now();
            auto result = real_vkCreateComputePipelines.load(std::memory_order_relaxed)(d,cache,n,i,a,p);
            Add(computePipelines,n); Add(pipelineNs,Elapsed(start)); return result;
        }
        std::atomic<PFN_vkAllocateMemory> real_vkAllocateMemory{};
        VKAPI_ATTR VkResult VKAPI_CALL Hook_vkAllocateMemory(VkDevice d, const VkMemoryAllocateInfo *i,
            const VkAllocationCallbacks *a, VkDeviceMemory *m) {
            auto result = real_vkAllocateMemory.load(std::memory_order_relaxed)(d,i,a,m);
            if (result == VK_SUCCESS) { Add(allocations); Add(allocatedBytes,i->allocationSize); }
            return result;
        }

        PFN_vkVoidFunction Intercept(const char *name, PFN_vkVoidFunction original) {
            if (!original || !name) return original;
#define MATCH(fn) if (std::strcmp(name,#fn)==0) { real_##fn.store(reinterpret_cast<PFN_##fn>(original), std::memory_order_relaxed); return reinterpret_cast<PFN_vkVoidFunction>(&Hook_##fn); }
            MATCH(vkCmdDraw)
            MATCH(vkCmdDrawIndexed)
            MATCH(vkCmdDrawIndirect)
            MATCH(vkCmdDrawIndexedIndirect)
            MATCH(vkCmdDispatch)
            MATCH(vkCmdDispatchIndirect)
            MATCH(vkCmdBeginRenderPass)
            MATCH(vkCmdPipelineBarrier)
            MATCH(vkCmdCopyImage)
            MATCH(vkCmdBlitImage)
            MATCH(vkQueueSubmit)
            MATCH(vkQueuePresentKHR)
            MATCH(vkCreateGraphicsPipelines)
            MATCH(vkCreateComputePipelines)
            MATCH(vkAllocateMemory)
#undef MATCH
            return original;
        }
        VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char *name) {
            auto original = realGdpa.load(std::memory_order_relaxed)(device,name);
            return Intercept(name,original);
        }
        VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance, const char *name) {
            auto original = realGipa(instance,name);
            if (!original || !name) return original;
            if (std::strcmp(name,"vkGetInstanceProcAddr")==0)
                return reinterpret_cast<PFN_vkVoidFunction>(&GetInstanceProcAddr);
            if (std::strcmp(name,"vkGetDeviceProcAddr")==0) {
                realGdpa.store(reinterpret_cast<PFN_vkGetDeviceProcAddr>(original),std::memory_order_relaxed);
                return reinterpret_cast<PFN_vkVoidFunction>(&GetDeviceProcAddr);
            }
            // Device commands are intercepted via GDPA, not GIPA, to avoid
            // mixing loader trampolines with device-specific function pointers.
            return original;
        }
    }

    PFN_vkGetInstanceProcAddr Install(PFN_vkGetInstanceProcAddr original, const std::string &reportPath) {
        if (!original) return original;
        realGipa = original;
        reportFile = reportPath;
        if (auto *f = std::fopen(reportFile.c_str(),"w")) {
            std::fputs("Strato Vulkan wrapper v1: host timings, recorded commands and cumulative allocation traffic per sample; not GPU execution time.\n",f);
            std::fclose(f);
        }
        return &GetInstanceProcAddr;
    }

    void WriteFrameSample(const char *frameSample) {
        auto d=Take(draws), ix=Take(indexed), ds=Take(dispatches), ba=Take(barriers), ib=Take(imageBarriers),
            bb=Take(bufferBarriers), rp=Take(passes), cp=Take(copies), bl=Take(blits), su=Take(submissions),
            pr=Take(presents), sn=Take(submitNs), pn=Take(presentNs), gp=Take(graphicsPipelines),
            cm=Take(computePipelines), pl=Take(pipelineNs), al=Take(allocations), ab=Take(allocatedBytes);
        if (auto *f=std::fopen(reportFile.c_str(),"a")) {
            std::fprintf(f,"%s\n",frameSample);
            std::fprintf(f,"vk draws=%llu indexed=%llu dispatch=%llu barriers=%llu image_barriers=%llu buffer_barriers=%llu renderpasses=%llu copy_image=%llu blit_image=%llu submits=%llu presents=%llu submit_cpu_ms=%.3f present_cpu_ms=%.3f graphics_pipelines=%llu compute_pipelines=%llu pipeline_cpu_ms=%.3f allocations=%llu allocated_mib=%.3f\n",
                (unsigned long long)d,(unsigned long long)ix,(unsigned long long)ds,(unsigned long long)ba,
                (unsigned long long)ib,(unsigned long long)bb,(unsigned long long)rp,(unsigned long long)cp,
                (unsigned long long)bl,(unsigned long long)su,(unsigned long long)pr,sn/1e6,pn/1e6,
                (unsigned long long)gp,(unsigned long long)cm,pl/1e6,(unsigned long long)al,ab/1048576.0);
            std::fclose(f);
        }
    }
}
