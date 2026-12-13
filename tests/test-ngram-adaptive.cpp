#include "ngram-adaptive.h"
#include "ngram-map.h"

#include <cstdlib>

#define CHECK(x) do { if (!(x)) std::abort(); } while (0)

static void test_rank() {
    llama_tokens history = {100};
    const llama_tokens match = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    history.insert(history.end(), match.begin(), match.end());
    history.insert(history.end(), 127, 17);
    history.insert(history.end(), match.end() - 10, match.end());
    history.insert(history.end(), 127, 18);
    history.insert(history.end(), match.begin(), match.end() - 1);
    int span = 0;
    CHECK(common_ngram_simple_draft({6, 12}, history, 16, &span) == llama_tokens(12, 18));
    CHECK(span == 10);
    CHECK(common_ngram_simple_draft({6, 12}, history, 16, &span, true) == llama_tokens(12, 17));
    CHECK(span == 16);
    CHECK(common_ngram_simple_draft({6, 127}, history, 16, &span, true) == llama_tokens(127, 17));
    CHECK(common_ngram_simple_draft({6, 12}, history, 99, &span, true).empty());
    CHECK(span == 0);

    llama_tokens limited = {100};
    limited.insert(limited.end(), match.begin(), match.end());
    limited.insert(limited.end(), 127, 17);
    for (int i = 0; i < 16; ++i) {
        limited.insert(limited.end(), match.end() - 6, match.end());
        limited.insert(limited.end(), 12, 20 + i);
    }
    limited.insert(limited.end(), match.begin(), match.end() - 1);
    CHECK(common_ngram_simple_draft({6, 12}, limited, 16, &span, true) == llama_tokens(12, 35));
    CHECK(span == 6);
    history.insert(history.begin() + 144, 4097, 17);
    CHECK(common_ngram_simple_draft({6, 12}, history, 16, &span, true) == llama_tokens(12, 18));
}

static void test_retry() {
    common_ngram_adaptive a;
    a.observe(8, 8, 600, 7, 127);
    a.observe(12, 0, 1000, 10, 127);
    CHECK(a.limit(127, 500) == 0);
    a.miss();
    a.observe(8, 8, 600, 20, 127);
    a.observe(8, 8, 600, 29, 8); // budget too small
    a.observe(8, 8, 600, 29, 127);
    a.miss(); // fallback/miss breaks the streak, not the measured rates
    a.observe(8, 8, 600, 38, 127);
    a.observe(8, 8, 600, 15, 127); // not a strong match
    a.observe(8, 8, 600, 47, 127);
    CHECK(a.limit(127, 500) == 8);
    a.observe(8, 8, 600, 56, 127);
    CHECK(a.limit(127, 500) == 12);
    auto failed_retry = a;
    failed_retry.observe(12, 0, 1100, 56, 127);
    CHECK(failed_retry.limit(127, 500) == 0);
    failed_retry.miss();
    for (int i = 0; i < 5; ++i) {
        failed_retry.observe(8, 8, 600, 60, 127);
        CHECK(failed_retry.limit(127, 500) == 8);
    }
    a.observe(12, 12, 700, 56, 127); // replace, not average with the stale rejection
    CHECK(a.limit(127, 500) == 31);
    a.observe(31, 31, 1300, 60, 127);
    a.observe(63, 63, 4000, 50, 127);
    CHECK(a.limit(127, 500) == 31);
    for (int i = 0; i < 3; ++i) {
        a.observe(31, 31, 1300, 60, 31); // concurrent window cannot arm a wide retry
        CHECK(a.probe_limit(127, 500, true) == 31);
    }
    a.observe(31, 31, 1300, 60, 127);
    a.observe(31, 31, 1300, 60, 127);
    CHECK(a.probe_limit(127, 500, true) == 63);
    CHECK(a.probe_limit(127, 500, false) == 31);
    CHECK(a.fit_wide(63, 15) == 31);
}

int main() {
    test_rank();
    test_retry();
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
