// tests/core/huge_pages_test.cpp - the rule that stops a fill asking for huge pages, and its watch on a real range.
// CPU only: whether the OS gives huge pages is its own business, so the watch is only checked to leave the bytes alone.
#include "basalt/core/huge_pages.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using basalt::core::HugeStep;
using basalt::core::huge_step;
using basalt::platform::HugePageCounts;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
HugePageCounts counts(uint64_t given, uint64_t fell_back) {
    HugePageCounts c;
    c.given = given;
    c.fell_back = fell_back;
    return c;
}
}  // namespace

int main() {
    const HugePageCounts from = counts(1000, 500);
    check(huge_step(from, from) == HugeStep::Open, "no faults: the step is open");
    check(huge_step(from, counts(1000 + 255, 500)) == HugeStep::Open, "255 faults: still open");
    check(huge_step(from, counts(1000 + 256, 500)) == HugeStep::Pays, "256 huge pages: it pays");
    check(huge_step(from, counts(1000 + 192, 500 + 64)) == HugeStep::Pays, "75% given: it pays");
    check(huge_step(from, counts(1000 + 191, 500 + 65)) == HugeStep::Fails, "just under 75%: it fails");
    check(huge_step(from, counts(1000 + 20, 500 + 236)) == HugeStep::Fails, "a wake's 8%: it fails");
    check(huge_step(from, counts(900, 400)) == HugeStep::Open, "counts that went back (a reset): open, not a step");

    // the watch on nothing, then on a real range it leaves as it found it
    { const basalt::core::HugePageWatch none(nullptr, 1 << 20, "nothing"); }
    std::vector<unsigned char> buf((size_t) 8 << 20, 0x5a);
    {
        const basalt::core::HugePageWatch watch(buf.data(), buf.size(), "a test range");
        std::memset(buf.data(), 0x3c, buf.size());
    }
    bool kept = true;
    for (unsigned char b : buf) kept &= b == 0x3c;
    check(kept, "the watched range keeps its bytes");
    std::printf("huge_pages_test: %d checks passed\n", checks);
    return 0;
}
