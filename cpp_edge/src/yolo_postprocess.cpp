#include "mawna_core.hpp"

#include <algorithm>
#include <vector>

namespace mawna {

namespace {

inline float compute_iou(const Detection& a, const Detection& b) {
    const float xx1 = std::max(a.x1, b.x1);
    const float yy1 = std::max(a.y1, b.y1);
    const float xx2 = std::min(a.x2, b.x2);
    const float yy2 = std::min(a.y2, b.y2);

    const float inter_w = std::max(0.0f, xx2 - xx1);
    const float inter_h = std::max(0.0f, yy2 - yy1);
    const float inter_area = inter_w * inter_h;
    if (inter_area <= 0.0f) return 0.0f;

    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float union_area = area_a + area_b - inter_area;
    return union_area > 0.0f ? (inter_area / union_area) : 0.0f;
}

} // namespace

std::vector<Detection> decode_yolov8_and_nms(
    const float* raw_output,
    int32_t num_classes,
    int32_t num_anchors,
    float conf_thresh,
    float iou_thresh,
    const LetterboxMeta& meta
) {
    // raw_output shape: [4 + num_classes, num_anchors] in row-major order
    std::vector<Detection> candidates;
    candidates.reserve(256);

    const float* cx_ptr = raw_output;
    const float* cy_ptr = raw_output + num_anchors;
    const float* w_ptr = raw_output + 2 * num_anchors;
    const float* h_ptr = raw_output + 3 * num_anchors;

    const float inv_scale = meta.scale > 0.0f ? (1.0f / meta.scale) : 1.0f;
    const float max_x = static_cast<float>(meta.src_w);
    const float max_y = static_cast<float>(meta.src_h);

    for (int32_t a = 0; a < num_anchors; ++a) {
        float best_score = conf_thresh;
        int32_t best_cls = -1;
        for (int32_t c = 0; c < num_classes; ++c) {
            const float score = raw_output[(4 + c) * num_anchors + a];
            if (score > best_score) {
                best_score = score;
                best_cls = c;
            }
        }
        if (best_cls < 0) continue;

        const float cx = cx_ptr[a];
        const float cy = cy_ptr[a];
        const float bw = w_ptr[a];
        const float bh = h_ptr[a];

        const float x1 = std::clamp((cx - 0.5f * bw - static_cast<float>(meta.pad_x)) * inv_scale, 0.0f, max_x);
        const float y1 = std::clamp((cy - 0.5f * bh - static_cast<float>(meta.pad_y)) * inv_scale, 0.0f, max_y);
        const float x2 = std::clamp((cx + 0.5f * bw - static_cast<float>(meta.pad_x)) * inv_scale, 0.0f, max_x);
        const float y2 = std::clamp((cy + 0.5f * bh - static_cast<float>(meta.pad_y)) * inv_scale, 0.0f, max_y);

        if (x2 > x1 && y2 > y1) {
            candidates.push_back(Detection{x1, y1, x2, y2, best_score, best_cls});
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });

    std::vector<Detection> kept;
    kept.reserve(candidates.size());
    std::vector<uint8_t> suppressed(candidates.size(), 0);

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) continue;
        kept.push_back(candidates[i]);
        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j] || candidates[i].class_id != candidates[j].class_id) continue;
            if (compute_iou(candidates[i], candidates[j]) > iou_thresh) {
                suppressed[j] = 1;
            }
        }
    }
    return kept;
}

} // namespace mawna
