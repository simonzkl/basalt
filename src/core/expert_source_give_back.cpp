// src/core/expert_source_give_back.cpp - the RAM copy of the experts giving pages back while the engine sleeps, and
// reading them back from the file after it wakes (at once, or in the background a chunk at a time).
#include "basalt/core/expert_source.hpp"
#include "basalt/core/huge_pages.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

namespace detail {

std::vector<DroppedPlace> resident_tail_places(const std::vector<uint64_t>& offsets,
                                               const std::vector<uint64_t>& layer_blob_bytes, int64_t n_expert,
                                               const std::vector<std::pair<uint64_t, uint64_t>>& free_places,
                                               uint64_t from, uint64_t end) {
    std::vector<DroppedPlace> out;
    if (from >= end || n_expert <= 0) return out;
    auto overlaps = [&](uint64_t off, uint64_t bytes) { return off < end && bytes > 0 && off + bytes > from; };
    for (size_t i = 0; i < offsets.size(); ++i) {
        const size_t layer = i / (size_t) n_expert;
        if (offsets[i] == kNoCacheComplement || layer >= layer_blob_bytes.size()) continue;
        if (overlaps(offsets[i], layer_blob_bytes[layer])) out.push_back({offsets[i], layer_blob_bytes[layer], i});
    }
    for (const auto& [off, bytes] : free_places)
        if (overlaps(off, bytes)) out.push_back({off, bytes, DroppedPlace::kFreePlace});
    std::sort(out.begin(), out.end(), [](const DroppedPlace& a, const DroppedPlace& b) { return a.off < b.off; });
    return out;
}

uint64_t resident_split_below(const std::vector<uint64_t>& offsets, const std::vector<uint64_t>& layer_blob_bytes,
                              int64_t n_expert, const std::vector<std::pair<uint64_t, uint64_t>>& free_places,
                              uint64_t at, uint64_t floor, uint64_t page) {
    if (page == 0 || n_expert <= 0) return floor;
    std::vector<std::pair<uint64_t, uint64_t>> spans;   // (start, end) of every place, in start order
    spans.reserve(offsets.size() + free_places.size());
    for (size_t i = 0; i < offsets.size(); ++i) {
        const size_t layer = i / (size_t) n_expert;
        if (offsets[i] == kNoCacheComplement || layer >= layer_blob_bytes.size()) continue;
        spans.emplace_back(offsets[i], offsets[i] + layer_blob_bytes[layer]);
    }
    for (const auto& [off, bytes] : free_places) spans.emplace_back(off, off + bytes);
    std::sort(spans.begin(), spans.end());
    uint64_t x = at / page * page;
    while (x > floor) {
        // places do not overlap: only the last one starting below x can cross it
        auto it = std::lower_bound(spans.begin(), spans.end(), std::make_pair(x, uint64_t{0}));
        if (it == spans.begin() || std::prev(it)->second <= x) return x;
        x = std::prev(it)->first / page * page;
    }
    return floor;
}

namespace {
// the page boundary after dropped[k] (capped at end), and whether the next place starts at or after it
uint64_t restore_reach(const std::vector<DroppedPlace>& dropped, size_t k, uint64_t reach, uint64_t end, uint64_t page,
                       bool& whole) {
    const uint64_t place_end = dropped[k].off + dropped[k].bytes;
    reach = std::min(end, std::max(reach, (place_end + page - 1) / page * page));
    whole = k + 1 == dropped.size() || dropped[k + 1].off >= reach;
    return reach;
}
}  // namespace

size_t resident_restore_count(const std::vector<DroppedPlace>& dropped, uint64_t from, uint64_t end, uint64_t page,
                              uint64_t budget, uint64_t& to) {
    to = from;
    if (page == 0) return 0;
    size_t taken = 0;
    uint64_t reach = from;
    for (size_t k = 0; k < dropped.size(); ++k) {
        bool whole = false;
        reach = restore_reach(dropped, k, reach, end, page, whole);
        if (reach - from > budget) break;
        if (!whole) continue;   // the next place crosses this boundary: the range cannot end here
        to = reach;
        taken = k + 1;
    }
    if (taken == dropped.size()) to = end;
    return taken;
}

uint64_t resident_restore_first(const std::vector<DroppedPlace>& dropped, uint64_t from, uint64_t end, uint64_t page) {
    if (page == 0) return end;
    uint64_t reach = from;
    for (size_t k = 0; k < dropped.size(); ++k) {
        bool whole = false;
        reach = restore_reach(dropped, k, reach, end, page, whole);
        if (whole) return k + 1 == dropped.size() ? end : reach;
    }
    return end;
}

}  // namespace detail

namespace {
const char* held_as(bool pinned, bool locked) { return pinned ? "page-locked" : locked ? "locked" : "pageable"; }
double mib_of(uint64_t b) { return (double) b / 1048576.0; }
}  // namespace

bool FileExpertSource::can_give_back() const {
    return basalt::platform::can_discard_pages() && complement_ready_ && complement_arena_ != nullptr &&
           !complement_allocation_.allocation_pinned();
}

uint64_t FileExpertSource::drop_end() const {
    const uint64_t page = basalt::platform::system_page_size();
    if (page == 0 || complement_arena_ == nullptr) return 0;
    // the arena's own whole pages: a pageable arena ends inside its last page, which the heap may share
    const uint64_t held = complement_allocation_.data() ? complement_allocation_.capacity() : complement_bytes_;
    return std::min((complement_bytes_ + page - 1) / page * page, held / page * page);
}

uint64_t FileExpertSource::drop_floor() const {
    if (!complement_pinned_ || unpinned_) return 0;
    const uint64_t page = basalt::platform::system_page_size();
    // a copy registered only up to its pin limit (the driver's cap) keeps that prefix; the rest is ordinary memory
    if (!complement_partial_ || complement_pin_limit_ >= complement_bytes_ || page == 0) return drop_end();
    return (complement_pin_limit_ + page - 1) / page * page;
}

// The loaded copy's places from `from` (a boundary no place crosses) on start given back, as a sleep leaves them: their
// experts are read from the file, and a read-back takes them as it takes what a sleep gave.
void FileExpertSource::leave_unread(uint64_t from) {
    const uint64_t places_end = std::min(drop_end(), complement_bytes_);
    dropped_ = detail::resident_tail_places(complement_offsets_, layer_blob_bytes_, n_expert_, spare_free_, from,
                                            places_end);
    for (const detail::DroppedPlace& p : dropped_)
        if (p.index != detail::DroppedPlace::kFreePlace) complement_offsets_[p.index] = kNoComplement;
    spare_free_.erase(std::remove_if(spare_free_.begin(), spare_free_.end(),
                                     [&](const std::pair<uint64_t, uint64_t>& f) { return f.first + f.second > from; }),
                      spare_free_.end());
    dropped_from_ = from;
    ++places_gen_;
}

// A place read back is its expert's again, unless the expert was placed while its place was given back (a RAM home a
// sleep gave it on leaving the cache, or a swap out of the cache that landed while the read-back ran): that place
// stays, and the one read back is a free place.
bool FileExpertSource::restore_place(const detail::DroppedPlace& p) {
    if (p.index == detail::DroppedPlace::kFreePlace || complement_offsets_[p.index] != kNoComplement) {
        spare_free_.emplace_back(p.off, p.bytes);
        return false;
    }
    complement_offsets_[p.index] = p.off;
    return true;
}

uint64_t FileExpertSource::dropped_bytes() const {
    uint64_t n = dropped_from_ == kNoComplement ? 0 : drop_end() - dropped_from_;
    if (!top_dropped_.empty()) n += top_bytes_;
    return n;
}

uint64_t FileExpertSource::dropped_experts() const {
    int64_t n = 0;
    for (const auto& p : dropped_) n += p.index != detail::DroppedPlace::kFreePlace;
    for (const auto& p : top_dropped_) n += p.index != detail::DroppedPlace::kFreePlace;
    return (uint64_t) n;
}

uint64_t FileExpertSource::drop_resident(uint64_t want, std::string& err) {
    err.clear();
    if (!complement_ready_) { err = "no RAM copy of the experts"; return 0; }
    if (streaming()) { err = "the RAM copy is being read back"; return 0; }
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t avail0 = basalt::platform::available_memory();
    const bool top_had = top_.arena != nullptr;
    if (!staged_.empty() || exchange_live() || !homes_pending_.empty()) { err = "an exchange is in flight"; return 0; }
    std::string why;   // why the loaded copy gives back no more
    // one pass: the loaded copy's pages from its end down, then the top-up region as a whole
    auto give = [&](const uint64_t ask) -> uint64_t {
        uint64_t given = 0;
        const uint64_t page = basalt::platform::system_page_size();
        // the loaded copy, from its end down
        const uint64_t end = drop_end(), floor = drop_floor();
        const uint64_t cur = dropped_from_ == kNoComplement ? end : dropped_from_;
        if (complement_allocation_.allocation_pinned()) why = "host VMM keeps the expert RAM pinned";
        else if (floor >= cur) {
            if (cur > 0) why = "the RAM copy is registered with the driver";
        } else if (ask > 0 && page > 0) {
            const uint64_t step = std::min(cur, (std::min(ask, cur) + page - 1) / page * page);
            std::vector<std::pair<uint64_t, uint64_t>> spares;
            for (const auto& f : spare_free_) if (f.first < complement_bytes_) spares.push_back(f);
            // from a boundary no place crosses: what is read back later is registered in ranges of whole places
            const uint64_t from = detail::resident_split_below(complement_offsets_, layer_blob_bytes_, n_expert_, spares,
                                                               cur - step, floor, page);
            // the places of the loaded copy only: the top-up region's start where it ends, inside its last page
            const uint64_t places_end = std::min(end, complement_bytes_);
            std::vector<detail::DroppedPlace> places = detail::resident_tail_places(
                complement_offsets_, layer_blob_bytes_, n_expert_, spares, from, places_end);
            uint8_t* arena = (uint8_t*) complement_arena_;
            const uint64_t lock_lo = std::max(from, complement_lock_off_);
            const uint64_t lock_hi = std::min(cur, complement_lock_off_ + complement_locked_);
            if (complement_locked_ > 0 && lock_lo < lock_hi) basalt::platform::unlock_resident(arena + lock_lo, lock_hi - lock_lo);
            if (!basalt::platform::discard_pages(arena + from, cur - from)) {
                if (complement_locked_ > 0 && lock_lo < lock_hi)
                    (void) basalt::platform::lock_resident(arena + lock_lo, lock_hi - lock_lo);
                why = "the OS did not take the RAM copy's pages back";
                return given;
            }
            if (from == floor && floor > 0) why = "the rest of the RAM copy is registered with the driver";
            for (const detail::DroppedPlace& p : places)
                if (p.index != detail::DroppedPlace::kFreePlace) complement_offsets_[p.index] = kNoComplement;
            spare_free_.erase(std::remove_if(spare_free_.begin(), spare_free_.end(),
                                             [&](const std::pair<uint64_t, uint64_t>& f) {
                                                 return f.first < places_end && f.first + f.second > from;
                                             }),
                              spare_free_.end());
            dropped_.insert(dropped_.end(), places.begin(), places.end());
            std::sort(dropped_.begin(), dropped_.end(),
                      [](const detail::DroppedPlace& a, const detail::DroppedPlace& b) { return a.off < b.off; });
            dropped_from_ = from;
            given += cur - from;
        }
        // then the top-up region, as a whole
        if (given < ask && top_.arena != nullptr) {
            const uint64_t lo = complement_bytes_, hi = homes_start();
            for (size_t i = 0; i < complement_offsets_.size(); ++i)
                if (complement_offsets_[i] != kNoComplement && complement_offsets_[i] >= lo && complement_offsets_[i] < hi) {
                    top_dropped_.push_back({complement_offsets_[i], layer_blob_bytes_[i / (size_t) n_expert_], i});
                    complement_offsets_[i] = kNoComplement;
                }
            for (size_t k = spare_free_.size(); k-- > 0;)
                if (spare_free_[k].first >= lo && spare_free_[k].first < hi) {
                    top_dropped_.push_back({spare_free_[k].first, spare_free_[k].second, detail::DroppedPlace::kFreePlace});
                    spare_free_.erase(spare_free_.begin() + (ptrdiff_t) k);
                }
            std::sort(top_dropped_.begin(), top_dropped_.end(),
                      [](const detail::DroppedPlace& a, const detail::DroppedPlace& b) { return a.off < b.off; });
            top_drop_pinned_ = top_.pinned;
            top_drop_locked_ = top_.locked > 0;
            free_region(top_);
            given += top_bytes_;
        }
        return given;
    };
    uint64_t given = give(want);
    // the RAM can rise by less than the pages given (pages never written are not held): until it shows what was
    // asked, more is given, a few passes at most
    int passes = 1;
    uint64_t more = given;
    for (; more > 0 && passes < 4; ++passes) {
        const uint64_t now = basalt::platform::available_memory();
        const uint64_t risen = now > avail0 ? now - avail0 : 0;
        if (risen >= want) break;
        more = give(want - risen);
        given += more;
    }
    const uint64_t avail1 = basalt::platform::available_memory();
    const uint64_t risen = avail1 > avail0 ? avail1 - avail0 : 0;
    if (given > 0) ++places_gen_;
    if (risen < want)   // the passes ran out while pages were still given, or nothing more was
        err = more > 0 ? "the RAM rose by " + std::to_string(risen >> 20) + " of the " + std::to_string(want >> 20) +
                             " MiB asked"
              : why.empty() ? "the RAM copy has nothing more to give back" : why;
    const uint64_t copy_end = drop_end();
    basalt::log::info("basalt", "FileExpertSource: SLEEP gave back %.0f MiB of the RAM copy for %.0f MiB asked in %.0f ms: "
                      "the loaded copy's pages from %.0f of %.0f MiB on (%s)%s%s; %llu experts read from the file "
                      "until the wake; RAM available %.0f -> %.0f MiB%s%s%s",
                      mib_of(given), mib_of(want),
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                      mib_of(dropped_from_ == kNoComplement ? copy_end : dropped_from_), mib_of(copy_end),
                      complement_pinned_ && !unpinned_ ? "still registered with the driver"
                      : complement_locked_ > 0 ? "locked" : "not registered",
                      top_had && top_.arena == nullptr ? ", and the top-up region of " : "",
                      top_had && top_.arena == nullptr
                          ? (std::to_string((top_bytes_ + (1u << 20) - 1) >> 20) + " MiB (" +
                             held_as(top_drop_pinned_, top_drop_locked_) + ")").c_str()
                          : "",
                      (unsigned long long) dropped_experts(), mib_of(avail0), mib_of(avail1),
                      passes > 1 ? (" (" + std::to_string(passes) + " passes: RAM rose by less than the pages given)").c_str() : "",
                      err.empty() ? "" : "; ", err.c_str());
    return given;
}

// ---- reading back what a sleep gave back.  read_back and read_top only read and register (any thread, no state the
// readers see); commit_read_back and commit_top publish (the main thread, where places may change).

bool FileExpertSource::read_back(ReadBack& rb, bool registers, std::string& err) {
    uint8_t* arena = (uint8_t*) complement_arena_;
    LoadPlan plan;
    const int file = fd_ >= 0 ? plan.file_fd(fd_) : plan.file(path_);
    for (const detail::DroppedPlace& p : rb.places) {
        if (p.index == detail::DroppedPlace::kFreePlace) continue;
        add_read(plan, file, (int64_t) (p.index / (size_t) n_expert_), (int64_t) (p.index % (size_t) n_expert_),
                 arena + (size_t) p.off);
    }
    Loader loader;
    std::string rerr;
    const auto t0 = std::chrono::steady_clock::now();
    bool read = plan.empty() || loader.run(plan, rerr);
    if (read && registers) {
        // The bytes no expert holds (the free places for the swaps, which sit after the experts, and any gap) are
        // written here, so the registration finds every page in RAM: left to it, it would take them from the OS while
        // it holds the driver, which RAM short of free pages after a long prompt's file reads makes seconds, and every
        // CUDA call of the requests waits for it.
        uint64_t at = rb.from;
        for (const detail::DroppedPlace& p : rb.places) {
            if (p.off > at) std::memset(arena + at, 0, (size_t) (p.off - at));
            if (p.index == detail::DroppedPlace::kFreePlace && p.off + p.bytes > std::max(at, p.off))
                std::memset(arena + std::max(at, p.off), 0, (size_t) (p.off + p.bytes - std::max(at, p.off)));
            at = std::max(at, p.off + p.bytes);
        }
        if (rb.to > at) std::memset(arena + at, 0, (size_t) (rb.to - at));
    }
    const auto t1 = std::chrono::steady_clock::now();
    rb.read_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!read) err = "reading the RAM copy back failed: " + rerr;
    if (read && registers) {   // the copy's next range: registered and read at its host address, as the rest
        const cudaError_t e = cudaHostRegister(arena + rb.from, (size_t) (rb.to - rb.from),
                                               cudaHostRegisterPortable | cudaHostRegisterMapped);
        rb.register_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        void* dev = nullptr;
        const bool same = e == cudaSuccess && cudaHostGetDevicePointer(&dev, arena + rb.from, 0) == cudaSuccess &&
                          dev == (void*) (arena + rb.from);
        if (!same) {
            if (e == cudaSuccess) (void) cudaHostUnregister(arena + rb.from);
            err = std::string("registering the RAM copy read back failed: ") +
                  (e != cudaSuccess ? cudaGetErrorString(e) : "its device address is not its host address");
            read = false;
        }
        rb.registered = read;
        (void) cudaGetLastError();
    }
    if (!read) (void) basalt::platform::discard_pages(arena + rb.from, rb.to - rb.from);
    return read;
}

void FileExpertSource::commit_read_back(const ReadBack& rb) {
    uint8_t* arena = (uint8_t*) complement_arena_;
    const uint64_t lock_lo = std::max(rb.from, complement_lock_off_);
    const uint64_t lock_hi = std::min(rb.to, complement_lock_off_ + complement_locked_);
    if (complement_locked_ > 0 && lock_lo < lock_hi) (void) basalt::platform::lock_resident(arena + lock_lo, lock_hi - lock_lo);
    if (rb.registered) {
        const size_t n = pin_units_.size() - 1;
        std::unique_ptr<std::atomic<int>[]> st(new std::atomic<int>[n + 1]);
        for (size_t i = 0; i < n; ++i) st[i].store(pin_state_[i].load());
        st[n].store(1);
        pin_state_ = std::move(st);
        pin_units_.push_back(rb.to);
    }
    for (const detail::DroppedPlace& p : rb.places) (void) restore_place(p);
    dropped_.erase(dropped_.begin(), dropped_.begin() + (ptrdiff_t) rb.places.size());
    dropped_from_ = rb.to >= drop_end() ? kNoComplement : rb.to;
    ++places_gen_;
}

bool FileExpertSource::read_top(ReadBack& rb, const std::vector<detail::DroppedPlace>& places, std::string& err) {
    rb.top = true;
    rb.places = places;
    // held as before it was given back
    if (!alloc_region(top_bytes_, top_drop_pinned_, top_drop_pinned_ || top_drop_locked_, rb.region)) {
        err = "no memory for the top-up region";
        return false;
    }
    LoadPlan plan;
    const int file = fd_ >= 0 ? plan.file_fd(fd_) : plan.file(path_);
    for (const detail::DroppedPlace& p : rb.places) {
        if (p.index == detail::DroppedPlace::kFreePlace) continue;
        add_read(plan, file, (int64_t) (p.index / (size_t) n_expert_), (int64_t) (p.index % (size_t) n_expert_),
                 (uint8_t*) rb.region.arena + (size_t) (p.off - complement_bytes_));
    }
    Loader loader;
    std::string rerr;
    if (!plan.empty() && !loader.run(plan, rerr)) {
        free_region(rb.region);
        err = "reading the top-up region back failed: " + rerr;
        return false;
    }
    return true;
}

void FileExpertSource::commit_top(const ReadBack& rb) {
    top_ = rb.region;
    for (const detail::DroppedPlace& p : rb.places) (void) restore_place(p);
    top_dropped_.clear();
    ++places_gen_;
}

bool FileExpertSource::read_back_registers(bool& registers) const {
    // A copy registered with the driver takes a read-back past what the driver registered, or where the wake's
    // registration ends, and registers what it reads there; anywhere else the GPU would get an alias of unregistered
    // pages, so those experts stay with the file.  A sleep that gave the whole copy back leaves the wake nothing to
    // register (its ranges are just {0}), and the read-back registers from there.
    const bool past_cap = dropped_from_ != kNoComplement && dropped_from_ >= drop_floor();
    registers = dropped_from_ != kNoComplement && !past_cap && complement_pinned_ && !unpinned_ && pin_state_ &&
                !pin_units_.empty() && pin_units_.back() == dropped_from_;
    return past_cap || registers;
}

bool FileExpertSource::restore_resident(uint64_t& restored, std::string& err) {
    restored = 0;
    err.clear();
    if (dropped_from_ == kNoComplement && top_dropped_.empty()) return true;
    if (unpinned_ && !pin_threads_.empty()) { err = "the RAM copy is being registered"; return false; }
    if (streaming()) { err = "the RAM copy is being read back"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t asked = dropped_bytes();
    bool registers = false;
    const bool copy = read_back_registers(registers);
    uint64_t budget = ram_room(asked, registers);
    const uint64_t budget0 = budget;
    const bool top_was_out = !top_dropped_.empty();
    bool ok = true;
    if (copy) {
        ReadBack rb;
        rb.from = dropped_from_;
        const size_t k = detail::resident_restore_count(dropped_, rb.from, drop_end(),
                                                        basalt::platform::system_page_size(), budget, rb.to);
        rb.places.assign(dropped_.begin(), dropped_.begin() + (ptrdiff_t) k);
        if (rb.to > rb.from) {
            const basalt::core::HugePageWatch huge((uint8_t*) complement_arena_ + rb.from, rb.to - rb.from,
                                                   "the RAM copy read back");
            if (!read_back(rb, registers, err)) ok = false;
            else {
                commit_read_back(rb);
                restored += rb.to - rb.from;
                budget -= std::min(budget, rb.to - rb.from);
            }
        }
    }
    // the top-up region is held as it was before (top_drop_pinned_), which is what its room counts
    if (ok && dropped_from_ == kNoComplement && !top_dropped_.empty() &&
        top_bytes_ <= std::min(budget, ram_room(top_bytes_, top_drop_pinned_))) {
        ReadBack rb;
        if (!read_top(rb, top_dropped_, err)) ok = false;
        else {
            commit_top(rb);
            restored += top_bytes_;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt", "FileExpertSource: read back %.0f of %.0f MiB of the RAM copy in %.0f ms (%.2f GB/s); "
                      "%.0f MiB above the reserve of %.0f MiB; top-up region %s; %llu experts stay with the file%s%s",
                      mib_of(restored), mib_of(asked), ms, ms > 0 ? (double) restored / 1e6 / ms : 0.0, mib_of(budget0),
                      mib_of(plan_reserve(basalt::platform::ram_reserve())),
                      !top_was_out ? "not given back" : top_dropped_.empty()
                          ? held_as(top_.pinned, top_.locked > 0) : "stays with the file",
                      (unsigned long long) dropped_experts(), err.empty() ? "" : "; ", err.c_str());
    return ok;
}

// ---- the read-back in the background
bool FileExpertSource::stream_start(std::string& err) {
    err.clear();
    if (streaming()) return true;
    if (dropped_from_ == kNoComplement && top_dropped_.empty()) return true;
    if (unpinned_) { err = "the RAM copy is not registered again yet"; return false; }
    bool registers = false;
    const bool copy = dropped_from_ != kNoComplement && read_back_registers(registers);
    if (dropped_from_ != kNoComplement && !copy) {
        err = "the RAM copy's registration does not end where the pages given back start";
        return false;
    }
    std::vector<detail::DroppedPlace> places = dropped_, top = top_dropped_;
    stream_quit_ = false;
    stream_done_ = false;
    stream_err_.clear();
    stream_read_ = stream_published_ = 0;
    stream_t0_ = std::chrono::steady_clock::now();
    stream_any_.store(false);
    const uint64_t from = dropped_from_, end = drop_end();
    int device = 0;   // the thread registers and allocates on the caller's device, as repin_start's
    if (cudaGetDevice(&device) != cudaSuccess) {
        device = -1;
        (void) cudaGetLastError();
    }
    stream_thr_ = std::thread([this, places = std::move(places), top = std::move(top), from, end, registers, device] {
        if (device >= 0) (void) cudaSetDevice(device);
        stream_run(places, top, from, end, registers);
    });
    basalt::log::info("basalt", "FileExpertSource: reading %.0f MiB of the RAM copy back in the background; its %llu "
                      "experts are read from the file until then", mib_of(dropped_bytes()),
                      (unsigned long long) dropped_experts());
    return true;
}

void FileExpertSource::stream_run(const std::vector<detail::DroppedPlace>& places,
                                  const std::vector<detail::DroppedPlace>& top, uint64_t from, uint64_t end,
                                  bool registers) {
    constexpr uint64_t kChunk = 512ull << 20;   // a chunk's pages are read, then registered, then published at once
    const basalt::core::HugePageWatch huge(end > from ? (uint8_t*) complement_arena_ + from : nullptr,
                                           end > from ? end - from : 0, "the RAM copy read back in the background");
    const uint64_t page = basalt::platform::system_page_size();
    size_t first = 0;
    bool said_wait = false;
    std::string err;
    // progress, every few seconds: the bytes and experts read (published by the main thread a little later)
    const uint64_t total = (end > from ? end - from : 0) + (top.empty() ? 0 : top_bytes_);
    size_t experts_total = 0, experts_read = 0;
    for (const auto& p : places) experts_total += p.index != detail::DroppedPlace::kFreePlace;
    for (const auto& p : top) experts_total += p.index != detail::DroppedPlace::kFreePlace;
    uint64_t done = 0;
    double read_ms = 0, register_ms = 0, register_max_ms = 0;   // the chunks' file reads and registrations so far
    auto said_at = std::chrono::steady_clock::now();
    auto progress = [&](const ReadBack& rb, size_t experts, uint64_t bytes) {
        experts_read += experts;
        done += bytes;
        read_ms += rb.read_ms;
        register_ms += rb.register_ms;
        register_max_ms = std::max(register_max_ms, rb.register_ms);
        // a registration holds the driver while it pins the pages: a long one can hold up the GPU work around it
        if (rb.register_ms >= 250.0)
            basalt::log::info("basalt", "FileExpertSource: the read-back registered %.0f MiB in %.0f ms", mib_of(bytes),
                              rb.register_ms);
        const auto now = std::chrono::steady_clock::now();
        if (now - said_at < std::chrono::seconds(5) || done >= total) return;
        said_at = now;
        const double s = std::chrono::duration<double>(now - stream_t0_).count();
        basalt::log::info("basalt", "FileExpertSource: read-back %.0f of %.0f MiB (%.0f%%), %.2f GB/s, %zu of %zu experts; "
                          "reading %.0f ms, registering %.0f ms (the longest %.0f ms)",
                          mib_of(done), mib_of(total), total > 0 ? 100.0 * (double) done / (double) total : 100.0,
                          s > 0 ? (double) done / 1e9 / s : 0.0, experts_read, experts_total, read_ms, register_ms,
                          register_max_ms);
    };
    auto experts_of = [](const ReadBack& rb) {
        size_t n = 0;
        for (const auto& p : rb.places) n += p.index != detail::DroppedPlace::kFreePlace;
        return n;
    };
    // waits for RAM (another program holds it) in steps, until it is there or the stream is stopped
    auto wait_room = [&](uint64_t need, bool pinned) {
        for (;;) {
            if (ram_room(total - done, pinned) >= need) return true;
            if (!said_wait) {
                basalt::log::info("basalt", "FileExpertSource: the read-back waits for %.0f MiB of RAM above the reserve",
                                  mib_of(need));
                said_wait = true;
            }
            std::unique_lock<std::mutex> lk(stream_mu_);
            if (stream_cv_.wait_for(lk, std::chrono::seconds(5), [&] { return stream_quit_; })) return false;
        }
    };
    while (from < end || first < places.size()) {
        {
            std::lock_guard<std::mutex> lk(stream_mu_);
            if (stream_quit_) break;
        }
        ReadBack rb;
        rb.from = from;
        const std::vector<detail::DroppedPlace> rest(places.begin() + (ptrdiff_t) first, places.end());
        const uint64_t need = rest.empty() ? 0 : detail::resident_restore_first(rest, from, end, page) - from;
        if (!wait_room(std::max(need, page), registers)) break;
        const size_t k = detail::resident_restore_count(rest, from, end, page,
                                                        std::max(need, std::min(kChunk, ram_room(total - done, registers))),
                                                        rb.to);
        if (rb.to <= from) break;
        rb.places.assign(rest.begin(), rest.begin() + (ptrdiff_t) k);
        if (!read_back(rb, registers, err)) {
            std::lock_guard<std::mutex> lk(stream_mu_);
            stream_err_ = err;
            break;
        }
        const uint64_t to = rb.to;
        progress(rb, experts_of(rb), to - from);
        {
            std::lock_guard<std::mutex> lk(stream_mu_);
            stream_read_ += to - from;
            stream_ready_.push_back(std::move(rb));
        }
        stream_any_.store(true, std::memory_order_release);
        first += k;
        from = to;
    }
    bool go_top = !top.empty() && first >= places.size() && from >= end;
    {
        std::lock_guard<std::mutex> lk(stream_mu_);
        go_top = go_top && !stream_quit_ && stream_err_.empty();
    }
    if (go_top && wait_room(top_bytes_, top_drop_pinned_)) {
        ReadBack rb;
        if (!read_top(rb, top, err)) {
            std::lock_guard<std::mutex> lk(stream_mu_);
            stream_err_ = err;
        } else {
            std::lock_guard<std::mutex> lk(stream_mu_);
            stream_read_ += top_bytes_;
            stream_ready_.push_back(std::move(rb));
        }
        stream_any_.store(true, std::memory_order_release);
    }
    std::lock_guard<std::mutex> lk(stream_mu_);
    stream_done_ = true;
    stream_any_.store(true, std::memory_order_release);   // the main thread joins at its next publish
}

uint64_t FileExpertSource::stream_publish() {
    if (!stream_any_.load(std::memory_order_acquire)) return 0;
    std::vector<ReadBack> ready;
    bool done = false;
    {
        std::lock_guard<std::mutex> lk(stream_mu_);
        ready.swap(stream_ready_);
        done = stream_done_;
        stream_any_.store(false, std::memory_order_relaxed);
    }
    uint64_t bytes = 0;
    for (const ReadBack& rb : ready) {
        if (rb.top) {
            commit_top(rb);
            bytes += top_bytes_;
        } else {
            commit_read_back(rb);
            bytes += rb.to - rb.from;
        }
    }
    stream_published_ += bytes;
    if (done) stream_finish();
    return bytes;
}

void FileExpertSource::stream_finish() {
    if (stream_thr_.joinable()) stream_thr_.join();
    // what was read but not taken yet is taken now (the caller stands where places may change)
    std::vector<ReadBack> ready;
    std::string err;
    {
        std::lock_guard<std::mutex> lk(stream_mu_);
        ready.swap(stream_ready_);
        err = stream_err_;
        stream_any_.store(false);
    }
    for (const ReadBack& rb : ready) {
        if (rb.top) commit_top(rb);
        else commit_read_back(rb);
        stream_published_ += rb.top ? top_bytes_ : rb.to - rb.from;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - stream_t0_).count();
    basalt::log::info("basalt", "FileExpertSource: the background read-back %s: %.0f MiB read back in %.1f s (%.2f GB/s); "
                      "%llu experts stay with the file%s%s", dropped_bytes() == 0 ? "is done" : "stopped",
                      mib_of(stream_published_), s, s > 0 ? (double) stream_published_ / 1e9 / s : 0.0,
                      (unsigned long long) dropped_experts(), err.empty() ? "" : "; ", err.c_str());
}

void FileExpertSource::stream_stop() {
    if (!stream_thr_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(stream_mu_);
        stream_quit_ = true;
    }
    stream_cv_.notify_all();
    stream_finish();
}

}  // namespace basalt::core
