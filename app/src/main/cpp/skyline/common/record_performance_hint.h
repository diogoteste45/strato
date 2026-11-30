// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <android/performance_hint.h>
#include <dlfcn.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>

namespace skyline::performance {
    // Resolve API 33 symbols at runtime so older devices still load libskyline.
    class RecordPerformanceHint {
        void *library{};
        APerformanceHintSession *session{};
        decltype(&APerformanceHint_reportActualWorkDuration) report{};
        decltype(&APerformanceHint_closeSession) close{};
      public:
        explicit RecordPerformanceHint(bool enabled) {
            if (!enabled) return;
            library = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
            if (!library) return;
            auto getManager = reinterpret_cast<decltype(&APerformanceHint_getManager)>(dlsym(library, "APerformanceHint_getManager"));
            auto create = reinterpret_cast<decltype(&APerformanceHint_createSession)>(dlsym(library, "APerformanceHint_createSession"));
            report = reinterpret_cast<decltype(report)>(dlsym(library, "APerformanceHint_reportActualWorkDuration"));
            close = reinterpret_cast<decltype(close)>(dlsym(library, "APerformanceHint_closeSession"));
            if (!getManager || !create || !report || !close) return;
            auto *manager = getManager();
            if (!manager) return;
            const int32_t tid = gettid();
            // A recording slot is CPU work, not an entire 33 ms frame.
            session = create(manager, &tid, 1, 4'000'000);
        }
        RecordPerformanceHint(const RecordPerformanceHint &) = delete;
        ~RecordPerformanceHint() {
            if (session) close(session);
            if (library) dlclose(library);
        }
        bool Active() const { return session != nullptr; }
        void Report(std::chrono::steady_clock::duration elapsed) {
            if (session) {
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
                if (ns > 0) report(session, ns);
            }
        }
    };
}
