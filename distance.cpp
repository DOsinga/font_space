#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int N = 64, R = 4;
constexpr int stride = N + 2 * R;

struct Point { float x, y; };

void segment(float* field, Point a, Point b) {
    float dx = b.x - a.x, dy = b.y - a.y;
    float inv = 1.f / (dx * dx + dy * dy);
    for (int j = 1 - R; j <= R; ++j) {
        float y = j - a.y;
        for (int i = 1 - R; i <= R; ++i) {
            float x = i - a.x;
            float t = std::clamp((x * dx + y * dy) * inv, 0.f, 1.f);
            float u = x - t * dx, v = y - t * dy;
            auto& d = field[j * stride + i];
            d = std::min(d, u * u + v * v);
        }
    }
}

float crossing(float a, float b) {
    return (127.5f - a) / (b - a);
}

void glyph(const uint8_t* src, uint8_t* out) {
    float squared[stride * stride];
    std::fill_n(squared, stride * stride, float(R * R));
    uint8_t padded[(N + 2) * (N + 2)] = {};
    for (int y = 0; y < N; ++y)
        std::copy_n(src + y * N, N, padded + (y + 1) * (N + 2) + 1);

    for (int y = -1; y < N; ++y) {
        for (int x = -1; x < N; ++x) {
            const auto* p = padded + (y + 1) * (N + 2) + (x + 1);
            int a = p[0], b = p[1], c = p[N + 3], d = p[N + 2];
            if (((a ^ b) | (a ^ c) | (a ^ d)) < 128) continue;
            Point cuts[4];
            int n = 0;
            if ((a ^ b) >= 128) cuts[n++] = {crossing(a, b), 0};
            if ((b ^ c) >= 128) cuts[n++] = {1, crossing(b, c)};
            if ((c ^ d) >= 128) cuts[n++] = {crossing(d, c), 1};
            if ((d ^ a) >= 128) cuts[n++] = {0, crossing(a, d)};
            auto* field = squared + (y + R) * stride + x + R;
            if (n == 4) {
                // In a saddle, join the two corners that dominate the bilinear interpolant.
                if ((2*a-255)*(2*c-255) < (2*b-255)*(2*d-255)) std::swap(cuts[1], cuts[3]);
                segment(field, cuts[2], cuts[3]);
            }
            segment(field, cuts[0], cuts[1]);
        }
    }
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            int k = y * N + x;
            float distance = std::sqrt(squared[(y + R) * stride + x + R]);
            int magnitude = int(distance * (127.5f / R));
            out[k] = src[k] >= 128 ? 128 + magnitude : 127 - magnitude;
        }
    }
}
}

extern "C" void distances(const uint8_t* src, uint8_t* out, int count) {
    for (int i = 0; i < count; ++i) glyph(src + i*N*N, out + i*N*N);
}
