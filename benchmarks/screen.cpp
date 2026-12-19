#include <algorithm>
#include <bit>
#include <cstdint>

extern "C" int64_t screen(int first, int stop, int n, const uint64_t* known, const float* areas,
                           const float* reciprocals, const uint64_t* glyphs, int32_t* witness) {
    int64_t count = 0;
    for (int i = first; i < stop; ++i) {
        const float* a = areas + i*64;
        const float* ia = reciprocals + i*64;
        for (int j = i+1; j < n; ++j) {
            uint64_t common = known[i] & known[j];
            double required = 0.8 * std::popcount(common);
            const float* b = areas + j*64;
            const float* ib = reciprocals + j*64;
            // Even perfect containment can only score min(area) / max(area).
            // Leave room for float rounding before checking exact overlaps in double.
            constexpr double slack = 0.001;
            float upper = 0;
            for (int k = 0; k < 64; ++k)
                upper += std::min(a[k],b[k]) * std::min(ia[k],ib[k]);
            if (upper + slack < required) continue;
            ++count;
            double left = upper + slack - required;
            double score = 0;
            while (common) {
                int k = std::countr_zero(common);
                common &= common - 1;
                const uint64_t* x = glyphs + (i*62+k)*64;
                const uint64_t* y = glyphs + (j*62+k)*64;
                int intersection = 0;
                for (int row = 0; row < 64; ++row)
                    intersection += std::popcount(x[row] & y[row]);
                int total = int(a[k] + b[k]) - intersection;
                double iou = double(intersection) / std::max(total, 1);
                score += iou;
                left -= std::min(a[k],b[k]) * std::min(ia[k],ib[k]) - iou;
                if (left < 0) break;
            }
            if (score + 1e-12 >= required) {
                witness[i] = j;
                witness[j] = i;
            }
        }
    }
    return count;
}
