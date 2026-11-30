// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <string>
#include <cstdint>
#include <vulkan/vulkan.h>

namespace skyline::gpu::diagnostics {
    // Strato uses one Vulkan device per emulation process.
    PFN_vkGetInstanceProcAddr Install(PFN_vkGetInstanceProcAddr original, const std::string &reportPath);
    enum class Command : unsigned { Draw, Indexed, RenderPass, Barrier, Submit, Present, Count };
    void RecordCommand(Command command, uint64_t count = 1);
    void RecordCopyStages(double destinationSubmit, double sourceSubmit, double backing, double destinationFence,
                          double semaphoreWait, double scheduler, double finish);
    void WriteFrameSample(const char *frameSample);
}
