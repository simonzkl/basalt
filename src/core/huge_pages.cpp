// src/core/huge_pages.cpp - see include/basalt/core/huge_pages.hpp.
#include "basalt/core/huge_pages.hpp"

#include "basalt/log.hpp"

#include <chrono>
#include <utility>

namespace basalt::core {

HugeStep huge_step(const platform::HugePageCounts& from, const platform::HugePageCounts& now) {
    const uint64_t given = now.given >= from.given ? now.given - from.given : 0;
    const uint64_t fell = now.fell_back >= from.fell_back ? now.fell_back - from.fell_back : 0;
    if (given + fell < kHugeStepFaults) return HugeStep::Open;
    return (double) given >= kHugeMinShare * (double) (given + fell) ? HugeStep::Pays : HugeStep::Fails;
}

HugePageWatch::HugePageWatch(void* base, uint64_t bytes, std::string what)
    : base_(base), bytes_(bytes), what_(std::move(what)) {
    platform::HugePageCounts start;
    if (base_ == nullptr || bytes_ == 0 || !platform::huge_page_counts(start)) return;
    platform::advise_hugepages(base_, bytes_);   // each fill asks for them first
    thr_ = std::thread([this, start] { run(start); });
}

HugePageWatch::~HugePageWatch() {
    if (!thr_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    thr_.join();
}

void HugePageWatch::run(platform::HugePageCounts start) {
    platform::HugePageCounts step = start, now;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (cv_.wait_for(lk, std::chrono::milliseconds(200), [&] { return stop_; })) return;
        }
        if (!platform::huge_page_counts(now)) return;
        const HugeStep s = huge_step(step, now);
        if (s == HugeStep::Open) continue;
        if (s == HugeStep::Pays) {
            step = now;
            continue;
        }
        platform::advise_no_hugepages(base_, bytes_);
        const uint64_t given = now.given - step.given, asked = given + (now.fell_back - step.fell_back);
        basalt::log::info("basalt", "huge pages: %s: only %llu of the last %llu faults got a huge page (%.0f%%, below "
                          "%.0f%%); the OS stalled %llu times compacting RAM for them (%llu failed) since the fill began, "
                          "which gave %.0f MiB of huge pages; the rest is filled with ordinary pages",
                          what_.c_str(), (unsigned long long) given, (unsigned long long) asked,
                          100.0 * (double) given / (double) asked, 100.0 * kHugeMinShare,
                          (unsigned long long) (now.compact_stalls - start.compact_stalls),
                          (unsigned long long) (now.compact_fails - start.compact_fails),
                          (double) (now.given - start.given) * 2.0);
        return;
    }
}

}  // namespace basalt::core
