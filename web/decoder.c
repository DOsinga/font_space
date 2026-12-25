#include <wasm_simd128.h>

typedef struct {
    float w0[1056][102], b0[1056];
    float w2[992 * 1056], b2[992];
    float w4[6144 * 992], b4[6144];
    float w6[192 * 9 * 96], b6[192];
    float w9[64 * 9 * 48], b9[64];
    float w12[4 * 9 * 16];
} Decoder;

static Decoder net;
static float embedding[40];

Decoder *weights(void) { return &net; }
float *style(void) { return embedding; }

typedef float float4 __attribute__((vector_size(16)));

static void silu(float *data, int count) {
    for (int i = 0; i < count; i += 4) {
        float4 x = (float4)wasm_v128_load(data + i);
        // Wasm has no exp. Split exp(-x) into 2^n and a Taylor series on ±log(2)/2.
        float4 t = (float4)wasm_f32x4_max(wasm_f32x4_splat(-64), (v128_t)-x);
        t = (float4)wasm_f32x4_min(wasm_f32x4_splat(64), (v128_t)t);
        float4 n = (float4)wasm_f32x4_nearest((v128_t)(t * 1.44269504f));
        float4 power = (float4)((wasm_i32x4_trunc_sat_f32x4((v128_t)n) + 127) << 23);
        float4 r = t - n * 0.69314718f;
        float4 p = 1.f + r * (1.f + r * (.5f + r * (1.f/6 + r * (1.f/24 + r * (1.f/120 + r/720)))));
        wasm_v128_store(data + i, (v128_t)(x / (1.f + power * p)));
    }
}

static inline float dot(const float *a, const float *b, int count) {
    float sum = 0;
    for (int i = 0; i < count; i++) sum += a[i] * b[i];
    return sum;
}

static void dense(const float *input, const float *w, const float *bias, float *output,
                  int inputs, int outputs) {
    for (int i = 0; i < outputs; i++)
        output[i] = bias[i] + dot(input, w + i * inputs, inputs);
    silu(output, outputs);
}

static void expand(const float *input, const float *w, const float *bias, float *output,
                   int size, int channels, int filters) {
    int stride = (size + 2) * channels;
    int pad = bias ? 1 : 0;
    int width = 2 * (size + pad);
    int depth = filters / 4;
    int row = 3 * channels;
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            const float *src = input + y * stride + x * channels;
            float *dst = output + ((2 * y + pad) * width + 2 * x + pad) * depth;
            for (int f = 0; f < filters; f++) {
                const float *kernel = w + f * 3 * row;
                float sum = bias ? bias[f] : 0;
                for (int k = 0; k < 3; k++)
                    sum += dot(src + k * stride, kernel + k * row, row);
                int pixel = (f & 1) + ((f & 2) ? width : 0);
                dst[pixel * depth + f / 4] = sum;
            }
        }
    }
    if (bias) silu(output, width * width * depth);
}

static float x[10 * 10 * 96], y[18 * 18 * 48], z[34 * 34 * 16];

float *features(int size) {
    return size == 8 ? x : size == 16 ? y : z;
}

float *predict(int letter) {
    static float a[1056], b[992], c[6144];
    static float logits[64 * 64];
    for (int i = 0; i < 1056; i++)
        a[i] = net.b0[i] + net.w0[i][40 + letter] + dot(embedding, net.w0[i], 40);
    silu(a, 1056);
    dense(a, net.w2, net.b2, b, 1056, 992);
    dense(b, net.w4, net.b4, c, 992, 6144);
    for (int i = 0; i < 64; i++) {
        int pixel = (i / 8 + 1) * 10 + i % 8 + 1;
        for (int j = 0; j < 96; j++) x[pixel * 96 + j] = c[j * 64 + i];
    }
    expand(x, net.w6, net.b6, y, 8, 96, 192);
    expand(y, net.w9, net.b9, z, 16, 48, 64);
    expand(z, net.w12, 0, logits, 32, 16, 4);
    return logits;
}
