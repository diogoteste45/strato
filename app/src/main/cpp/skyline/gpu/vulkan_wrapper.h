// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <string>
#include <vulkan/vulkan.h>

namespace skyline::gpu::diagnostics {
    // Strato uses one Vulkan device per emulation process.
    PFN_vkGetInstanceProcAddr Install(PFN_vkGetInstanceProcAddr original, const std::string &reportPath);
    void WriteFrameSample(const char *frameSample);
}
