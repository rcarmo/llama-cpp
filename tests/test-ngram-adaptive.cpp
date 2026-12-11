#include "ngram-adaptive.h"

#include <cstdlib>

#define CHECK(x) do { if (!(x)) std::abort(); } while (0)

int main() {
    common_ngram_adaptive a, b;
    CHECK(a.limit(31, 100) == 8);
    CHECK(a.limit(31, 5) == 5);
    a.observe(5, 5, 100);
    CHECK(a.limit(31, 100) == 8);
    a.observe(8, 8, 900);
    CHECK(a.limit(31, 100) == 12);
    a.observe(12, 12, 1000);
    CHECK(a.limit(31, 100) == 31);
    CHECK(b.limit(31, 100) == 8);
    a.observe(31, 31, 5000);
    CHECK(a.limit(31, 100) == 12); // wider verification was slower
    a.observe(12, 12, 1000);
    CHECK(a.limit(31, 100) == 12); // retain the measured disadvantage
    a.observe(12, 5, 2000);
    CHECK(a.limit(31, 100) == 0);
    a.miss();
    CHECK(a.limit(6, 100) == 6);
    a.observe(8, 8, 900);
    a.miss();
    CHECK(a.limit(31, 100) == 8);
    a = {};
    a.observe(8, 8, 900);
    a.observe(12, 12, 1000);
    a.observe(31, 31, 1400);
    CHECK(a.limit(31, 100) == 31);
    CHECK(a.probe_limit(127, 256, false) == 31);
    CHECK(a.probe_limit(127, 256, true) == 63);
    CHECK(a.probe_limit(127, 61, true) == 61);
    CHECK(a.fit_wide(63, 15) == 31);
    CHECK(a.fit_wide(62, 16) == 31);
    CHECK(a.fit_wide(63, 16) == 63);
    a.observe(63, 63, 2300);
    CHECK(a.probe_limit(127, 256, true) == 127);
    CHECK(a.fit_wide(127, 31) == 63);
    CHECK(a.fit_wide(127, 32) == 127);
    a.observe(127, 127, 10000);
    CHECK(a.probe_limit(127, 256, true) == 63);
    a.observe(63, 31, 3300);
    CHECK(a.probe_limit(127, 256, true) == 0);
    a.miss();
    CHECK(a.probe_limit(127, 256, true) == 8);

    common_ngram_verification v = {0, 0, 123};
    v.record(31, 7);
    v.record(8, 8); // replay includes a replacement token
    CHECK(v.offered == 31 && v.committed(8) == 7 && v.committed(6) == 6 && v.start_us == 123);
    a.observe(v.offered, v.committed(8), 5000);
    CHECK(a.limit(31, 100) == 0);

    v = {};
    v.record(8, 0);
    v.record(1, 1);
    CHECK(v.offered == 8 && v.committed(1) == 0);
    a = {};
    a.observe(v.offered, v.committed(1), 2000);
    CHECK(a.limit(31, 100) == 0);
    a.miss();
    CHECK(a.limit(31, 100) == 8);
}
