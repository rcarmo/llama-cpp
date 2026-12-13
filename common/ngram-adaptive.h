#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// One controller per request/sequence. Widths are the CIX screening points,
// not the TensorFold GPU cost model. Learn from committed target windows only.
struct common_ngram_adaptive {
    static constexpr std::array<int, 5> widths = {8, 12, 31, 63, 127};
    static constexpr int normal_cap = 31;

    int limit(int cap, int remaining) const {
        return fallback ? 0 : std::min({widths[level], cap, remaining});
    }

    int probe_limit(int cap, int remaining, bool alone) const {
        return limit(alone ? cap : std::min(cap, normal_cap), remaining);
    }

    // Wide rungs must fit both the known continuation and the actual matched span.
    static int fit_wide(int offered, int match) {
        if (offered >= 127 && match >= 32) return 127;
        if (offered >= 63 && match >= 16) return 63;
        return std::min(offered, normal_cap);
    }

    // Called on a lookup miss or the one round reserved for the next drafter.
    void miss() {
        level = 0;
        fallback = false;
        strong_copies = 0;
        retry_pending = false;
    }

    void observe(int offered, int accepted, int64_t elapsed_us, int retry_match = 0, int retry_ceiling = 0) {
        if (offered <= 0) {
            return;
        }
        accepted = std::clamp(accepted, 0, offered);
        const bool retry = retry_pending && offered == widths[level];
        retry_pending = false;
        // A wide attempt may have used a smaller bucket because of the match or row budget.
        if (widths[level] > normal_cap && offered < widths[level]) {
            while (level > 2 && offered < widths[level]) {
                --level;
            }
        }
        if (offered == widths[level] && elapsed_us > 0) {
            const double rate = double(accepted + 1) / double(elapsed_us);
            auto & ewma = rates[level];
            ewma = !retry && ewma > 0 ? 0.75 * ewma + 0.25 * rate : rate;
        }
        if (accepted < offered) {
            if (accepted * 2 < offered) {
                fallback = true;
            }
            level = 0;
            strong_copies = 0;
            return;
        }
        // A clipped proposal does not establish that the current bucket fits.
        if (offered != widths[level]) {
            strong_copies = 0;
            return;
        }
        if (level && rates[level] > 0 && rates[level - 1] > 0 && rates[level] < 0.97 * rates[level - 1]) {
            --level;
            strong_copies = 0;
            return;
        }
        const size_t next = level + 1;
        if (next == widths.size()) {
            return;
        }
        if (rates[next] == 0 || rates[next] >= 0.97 * rates[level]) {
            level = next;
            strong_copies = 0;
            return;
        }

        const int min_span = widths[next] == 127 ? 32 : 16;
        if (retry_ceiling < widths[next] || retry_match < min_span || retried[next]) {
            strong_copies = 0;
        } else if (++strong_copies == 2) {
            // Reprice a stale rung once. Keep the usual rejection and cost backoff.
            retried[next] = true;
            retry_pending = true;
            level = next;
            strong_copies = 0;
        }
    }

private:
    std::array<double, widths.size()> rates = {};
    std::array<bool, widths.size()> retried = {};
    size_t level = 0;
    int strong_copies = 0;
    bool retry_pending = false;
    bool fallback = false;
};

// Keep the initial verification outcome across recurrent checkpoint replays.
// A replay can shorten the committed prefix, but cannot turn a miss into a hit.
struct common_ngram_verification {
    int offered = 0;
    int accepted = 0;
    int64_t start_us = 0;

    void record(int count, int prefix) {
        if (!offered) {
            offered = count;
            accepted = prefix;
        }
    }

    int committed(int prefix) const {
        return std::min(accepted, prefix);
    }
};
