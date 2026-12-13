#include "q5-pair.h"
#include "quants.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#include <string.h>

static inline __m256i scale_shuffle(int i) {
    const char a = 2 * i;
    return _mm256_setr_epi8(a, a + 1, a, a + 1, a, a + 1, a, a + 1,
                            a, a + 1, a, a + 1, a, a + 1, a, a + 1,
                            a, a + 1, a, a + 1, a, a + 1, a, a + 1,
                            a, a + 1, a, a + 1, a, a + 1, a, a + 1);
}

static inline float sum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

static void q5_pair_avx2(int n, float * out, size_t stride, const block_q5_K * x,
                         const block_q8_K * y0, const block_q8_K * y1) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone = _mm256_set1_epi8(1);
    __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    float summs[2] = {0.0f, 0.0f};
    const block_q8_K * ys[2] = {y0, y1};

    for (int i = 0; i < n / QK_K; ++i) {
        uint32_t utmp[4];
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);

        for (int col = 0; col < 2; ++col) {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) ys[col][i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                               _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[col] += -ys[col][i].d * ggml_fp16_to_fp32(x[i].dmin) * _mm_extract_epi32(hsum, 0);
        }

        const __m256i hbits = _mm256_loadu_si256((const __m256i *) x[i].qh);
        __m256i hmask = mone;
        __m256i sumi[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        const uint8_t * q5 = x[i].qs;
        const int8_t * q8[2] = {ys[0][i].qs, ys[1][i].qs};
        int bit = 0;

        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, scale_shuffle(2*j + 0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, scale_shuffle(2*j + 1));
            const __m256i q5bits = _mm256_loadu_si256((const __m256i *) q5);
            q5 += 32;
            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);
            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            for (int col = 0; col < 2; ++col) {
                __m256i p16_0 = _mm256_maddubs_epi16(q5_0, _mm256_loadu_si256((const __m256i *) q8[col]));
                __m256i p16_1 = _mm256_maddubs_epi16(q5_1, _mm256_loadu_si256((const __m256i *) (q8[col] + 32)));
                q8[col] += 64;
                p16_0 = _mm256_madd_epi16(scale_0, p16_0);
                p16_1 = _mm256_madd_epi16(scale_1, p16_1);
                sumi[col] = _mm256_add_epi32(sumi[col], _mm256_add_epi32(p16_0, p16_1));
            }
        }

        const float xd = ggml_fp16_to_fp32(x[i].d);
        for (int col = 0; col < 2; ++col) {
            const __m256 d = _mm256_set1_ps(ys[col][i].d * xd);
            acc[col] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi[col]), acc[col]);
        }
    }

    out[0] = sum8(acc[0]) + summs[0];
    out[stride] = sum8(acc[1]) + summs[1];
}

#endif

bool ggml_cpu_q5_pair_supported(void) {
#if defined(__AVX2__) && defined(__FMA__)
    return true;
#else
    return false;
#endif
}

void ggml_cpu_q5_pair(int n, float * out, size_t stride, const block_q5_K * x,
                      const block_q8_K * y0, const block_q8_K * y1) {
#if defined(__AVX2__) && defined(__FMA__)
    GGML_ASSERT(n % QK_K == 0);
    q5_pair_avx2(n, out, stride, x, y0, y1);
#else
    ggml_vec_dot_q5_K_q8_K(n, out, 0, x, 0, y0, 0, 1);
    ggml_vec_dot_q5_K_q8_K(n, out + stride, 0, x, 0, y1, 0, 1);
#endif
}
