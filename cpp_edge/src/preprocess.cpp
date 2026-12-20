#include "mawna_core.hpp"

#include <algorithm>
#include <cmath>

namespace mawna {

LetterboxMeta letterbox_bgr_to_nchw(
    const uint8_t* src_bgr,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_size,
    float* dst_nchw
) {
    const float scale = std::min(
        static_cast<float>(dst_size) / static_cast<float>(src_w),
        static_cast<float>(dst_size) / static_cast<float>(src_h)
    );
    const int32_t new_w = std::max(1, static_cast<int32_t>(std::round(src_w * scale)));
    const int32_t new_h = std::max(1, static_cast<int32_t>(std::round(src_h * scale)));
    const int32_t pad_x = (dst_size - new_w) / 2;
    const int32_t pad_y = (dst_size - new_h) / 2;

    const int32_t plane_size = dst_size * dst_size;
    constexpr float kPadVal = 114.0f / 255.0f;
    std::fill(dst_nchw, dst_nchw + 3 * plane_size, kPadVal);

    float* ch_r = dst_nchw;
    float* ch_g = dst_nchw + plane_size;
    float* ch_b = dst_nchw + 2 * plane_size;

    const float inv_scale_x = static_cast<float>(src_w) / static_cast<float>(new_w);
    const float inv_scale_y = static_cast<float>(src_h) / static_cast<float>(new_h);
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int32_t dy = 0; dy < new_h; ++dy) {
        const float sy_f = (dy + 0.5f) * inv_scale_y - 0.5f;
        const int32_t sy0 = std::clamp(static_cast<int32_t>(std::floor(sy_f)), 0, src_h - 1);
        const int32_t sy1 = std::min(sy0 + 1, src_h - 1);
        const float wy1 = std::max(0.0f, sy_f - static_cast<float>(sy0));
        const float wy0 = 1.0f - wy1;

        const int32_t out_row = (dy + pad_y) * dst_size + pad_x;
        const uint8_t* row0 = src_bgr + sy0 * src_w * 3;
        const uint8_t* row1 = src_bgr + sy1 * src_w * 3;

        for (int32_t dx = 0; dx < new_w; ++dx) {
            const float sx_f = (dx + 0.5f) * inv_scale_x - 0.5f;
            const int32_t sx0 = std::clamp(static_cast<int32_t>(std::floor(sx_f)), 0, src_w - 1);
            const int32_t sx1 = std::min(sx0 + 1, src_w - 1);
            const float wx1 = std::max(0.0f, sx_f - static_cast<float>(sx0));
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const int32_t idx00 = sx0 * 3;
            const int32_t idx01 = sx1 * 3;

            const float b = w00 * row0[idx00 + 0] + w01 * row0[idx01 + 0] + w10 * row1[idx00 + 0] + w11 * row1[idx01 + 0];
            const float g = w00 * row0[idx00 + 1] + w01 * row0[idx01 + 1] + w10 * row1[idx00 + 1] + w11 * row1[idx01 + 1];
            const float r = w00 * row0[idx00 + 2] + w01 * row0[idx01 + 2] + w10 * row1[idx00 + 2] + w11 * row1[idx01 + 2];

            const int32_t out_idx = out_row + dx;
            ch_r[out_idx] = r * kInv255;
            ch_g[out_idx] = g * kInv255;
            ch_b[out_idx] = b * kInv255;
        }
    }

    return LetterboxMeta{scale, pad_x, pad_y, src_w, src_h, dst_size};
}

} // namespace mawna
