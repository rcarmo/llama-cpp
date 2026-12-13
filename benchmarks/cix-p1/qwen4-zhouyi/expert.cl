#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#if VECTOR
typedef unsigned char u8x32 __attribute__((vector_size(32)));
typedef char i8x32 __attribute__((vector_size(32)));
typedef int i32x8 __attribute__((vector_size(32)));
typedef bool mask32 __attribute__((ext_vector_type(32)));
typedef bool mask8 __attribute__((ext_vector_type(8)));
#endif

// One cache-line-aligned range of output rows per TEC. The host gives the
// CPU the remaining rows from the same weights and packed input.
__kernel void expert(__global float * out, __global const unsigned char * weights,
                     __global const unsigned char * input, __global const char * iq4_values,
                     const int core_id, const int tile_count) {
    const int blocks = K / 256;
    for (int tile = core_id; tile < tile_count; tile += TASKS) {
        const int group = tile / (N / TILE);
        for (int offset = 0; offset < TILE; ++offset) {
            const int row = tile * TILE + offset;
            for (int j = 0; j < WIDTH; ++j) {
                float value = 0;
                for (int b = 0; b < blocks; ++b) {
                    __global const unsigned char * w = weights + (row * blocks + b) * WEIGHT_BLOCK;
#if VECTOR
                    __global const unsigned char * x = input + ((group * WIDTH + j) * blocks + b) * 320;
                    __global const float * ws = (__global const float *) (w + 256);
                    __global const float * xs = (__global const float *) (x + 256);
                    for (int s = 0; s < 8; ++s) {
                        const u8x32 weights32 = ((__global const u8x32 *) w)[s];
                        const i8x32 input32 = ((__global const i8x32 *) x)[s];
                        const i32x8 dots = __builtin_aipu_qdot_tub_tb_pb((i32x8)(0,0,0,0,0,0,0,0), weights32, input32, (mask32)(1));
                        const int dot = __builtin_aipu_rpadd_tw_pw(dots, dots, (mask8)(1))[0];
                        value += xs[s] * (ws[s] * (float) dot + ws[8 + s] * xs[8 + s]);
                    }
#else
                    __global const unsigned char * x = input + ((group * WIDTH + j) * blocks + b) * 292;
                    const float dx = *(__global const float *) x;
                    const float dw = (float) *(__global const half *) w;
                    __global const char * qx = (__global const char *) (x + 4);
                    int sum = 0;
#if IQ4
                    const int high = w[2] | ((int) w[3] << 8);
                    for (int s = 0; s < 8; ++s) {
                        const int lsb = (w[4 + s/2] >> ((s & 1)*4)) & 15;
                        const int scale = (lsb | (((high >> (2*s)) & 3) << 4)) - 32;
                        int dot = 0;
                        for (int p = 0; p < 16; ++p) {
                            const unsigned int packed = w[8 + 16*s + p];
                            dot += (int) qx[32*s + p] * iq4_values[packed & 15];
                            dot += (int) qx[32*s + p + 16] * iq4_values[packed >> 4];
                        }
                        sum += dot * scale;
                    }
                    value += dx * dw * (float) sum;
#else
                    __global const unsigned char * scales = w + 4;
                    __global const short * bsums = (__global const short *) (x + 260);
                    int offset_sum = 0;
                    for (int s = 0; s < 8; ++s) {
                        const int scale = s < 4 ? scales[s] & 63 : (scales[s + 4] & 15) | ((scales[s - 4] >> 6) << 4);
                        const int min = s < 4 ? scales[s + 4] & 63 : (scales[s + 4] >> 4) | ((scales[s] >> 6) << 4);
                        const int shift = (s & 1)*4;
                        int dot = 0;
                        for (int p = 0; p < 32; ++p) {
                            const int code = (w[16 + (s/2)*32 + p] >> shift) & 15;
                            dot += (int) qx[32*s + p] * code;
                        }
                        sum += scale * dot;
                        offset_sum += min * ((int) bsums[2*s] + bsums[2*s + 1]);
                    }
                    const float dm = (float) *(__global const half *) (w + 2);
                    value += dx * (dw * (float) sum - dm * (float) offset_sum);
#endif
#endif
                }
                out[row * WIDTH + j] = value;
            }
        }
    }
}
