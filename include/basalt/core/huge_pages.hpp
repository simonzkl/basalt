// include/basalt/core/huge_pages.hpp - huge pages for a large fill while the OS gives them cheaply.
//
// A large block of RAM (the RAM copy of the experts, a read-back after a sleep) asks for 2 MiB transparent huge pages.
// In RAM that is fragmented, each one a fault asks for makes the OS reclaim and compact first, and it mostly fails and
// gives ordinary pages anyway: one wake read 20 GB back with 8826 of 9630 faults falling back after 20253 compaction
// stalls, at a third of the disk's speed.  So a fill tries huge pages, and once a step of it shows the OS giving few of
// them, the rest is filled with ordinary pages.
#pragma once

#include "basalt/platform/memory.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace basalt::core {

/// A step of a fill: this many faults that asked for a huge page (512 MiB of 2 MiB pages).
constexpr uint64_t kHugeStepFaults = 256;
/// The share of a step's faults that must get a huge page for the fill to keep asking for them.
constexpr double kHugeMinShare = 0.75;

enum class HugeStep { Open, Pays, Fails };
/// A step from the counts `from` to `now`: still open (fewer than kHugeStepFaults faults asked), or done, and whether
/// enough of them got a huge page.
HugeStep huge_step(const platform::HugePageCounts& from, const platform::HugePageCounts& now);

/// Watches the fill of [base, base + bytes) on a thread of its own, from construction to destruction.  The range asks
/// for huge pages first; when a step gives fewer than kHugeMinShare of them, the rest of the range is filled with
/// ordinary pages, and a log line says so with the counts.  The OS's counts are system-wide, so the fill should be the
/// main thing faulting pages in meanwhile.  Nothing happens where the OS keeps no counts, or for an empty range.
class HugePageWatch {
public:
    HugePageWatch(void* base, uint64_t bytes, std::string what);
    ~HugePageWatch();
    HugePageWatch(const HugePageWatch&) = delete;
    HugePageWatch& operator=(const HugePageWatch&) = delete;

private:
    void run(platform::HugePageCounts start);
    void* base_;
    uint64_t bytes_;
    std::string what_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::thread thr_;
};

}  // namespace basalt::core
