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
    }

    void observe(int offered, int accepted, int64_t elapsed_us) {
        if (offered <= 0) {
            return;
        }
        accepted = std::clamp(accepted, 0, offered);
        // A wide attempt may have used a smaller bucket because of the match or row budget.
        if (widths[level] > normal_cap && offered < widths[level]) {
            while (level > 2 && offered < widths[level]) {
                --level;
            }
        }
        if (offered == widths[level] && elapsed_us > 0) {
            const double rate = double(accepted + 1) / double(elapsed_us);
            auto & ewma = rates[level];
            ewma = ewma > 0 ? 0.75 * ewma + 0.25 * rate : rate;
        }
        if (accepted < offered) {
            if (accepted * 2 < offered) {
                fallback = true;
            }
            level = 0;
            return;
        }
        // A clipped proposal does not establish that the current bucket fits.
        if (offered != widths[level]) {
            return;
        }
        if (level && rates[level] > 0 && rates[level - 1] > 0 && rates[level] < 0.97 * rates[level - 1]) {
            --level;
            return;
        }
        if (level + 1 < widths.size() &&
                (rates[level + 1] == 0 || rates[level + 1] >= 0.97 * rates[level])) {
            ++level;
        }
    }

private:
    std::array<double, widths.size()> rates = {};
    size_t level = 0;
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
