#include "mawna_core.hpp"
#include "onnx_engine.hpp"

#include <algorithm>
#include <cstring>

extern "C" {

MAWNA_API void mawna_letterbox_bgr_to_nchw(
    const uint8_t* src_bgr,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_size,
    float* dst_nchw,
    float* out_scale,
    int32_t* out_pad_x,
    int32_t* out_pad_y
) {
    const auto meta = mawna::letterbox_bgr_to_nchw(src_bgr, src_w, src_h, dst_size, dst_nchw);
    if (out_scale) *out_scale = meta.scale;
    if (out_pad_x) *out_pad_x = meta.pad_x;
    if (out_pad_y) *out_pad_y = meta.pad_y;
}

MAWNA_API int32_t mawna_decode_yolov8_nms(
    const float* raw_output,
    int32_t num_classes,
    int32_t num_anchors,
    float conf_thresh,
    float iou_thresh,
    float scale,
    int32_t pad_x,
    int32_t pad_y,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_size,
    mawna::Detection* out_detections,
    int32_t max_detections
) {
    const mawna::LetterboxMeta meta{scale, pad_x, pad_y, src_w, src_h, dst_size};
    const auto dets = mawna::decode_yolov8_and_nms(
        raw_output, num_classes, num_anchors, conf_thresh, iou_thresh, meta
    );
    const int32_t count = std::min<int32_t>(static_cast<int32_t>(dets.size()), max_detections);
    for (int32_t i = 0; i < count; ++i) {
        out_detections[i] = dets[i];
    }
    return count;
}

MAWNA_API int32_t mawna_astar_plan(
    const mawna::AStarNodeInput* nodes,
    int32_t num_nodes,
    int32_t start_id,
    int32_t goal_id,
    float weight,
    int32_t* out_path_ids,
    int32_t max_path_len,
    int32_t* out_expanded_nodes,
    float* out_total_cost
) {
    std::vector<mawna::AStarNodeInput> vec(nodes, nodes + num_nodes);
    const auto res = mawna::run_turn_penalized_astar(vec, start_id, goal_id, weight);
    if (out_expanded_nodes) *out_expanded_nodes = res.expanded_nodes;
    if (out_total_cost) *out_total_cost = res.total_cost;
    const int32_t len = std::min<int32_t>(static_cast<int32_t>(res.path_ids.size()), max_path_len);
    for (int32_t i = 0; i < len; ++i) {
        out_path_ids[i] = res.path_ids[i];
    }
    return len;
}

#ifdef MAWNA_HAS_ONNXRUNTIME
MAWNA_API void* mawna_ort_create(const char* model_path, int32_t num_threads) {
    try {
        return new mawna::OnnxYoloEngine(model_path, num_threads);
    } catch (...) {
        return nullptr;
    }
}

MAWNA_API void mawna_ort_destroy(void* handle) {
    delete static_cast<mawna::OnnxYoloEngine*>(handle);
}

MAWNA_API int32_t mawna_ort_infer_yolo(
    void* handle,
    const uint8_t* src_bgr,
    int32_t src_w,
    int32_t src_h,
    int32_t input_size,
    float conf_thresh,
    float iou_thresh,
    mawna::Detection* out_detections,
    int32_t max_detections,
    double* out_preprocess_ms,
    double* out_infer_ms,
    double* out_postprocess_ms
) {
    if (!handle) return -1;
    auto* engine = static_cast<mawna::OnnxYoloEngine*>(handle);
    const auto res = engine->infer_bgr(src_bgr, src_w, src_h, input_size, conf_thresh, iou_thresh);
    if (out_preprocess_ms) *out_preprocess_ms = res.preprocess_ms;
    if (out_infer_ms) *out_infer_ms = res.infer_ms;
    if (out_postprocess_ms) *out_postprocess_ms = res.postprocess_ms;
    const int32_t count = std::min<int32_t>(static_cast<int32_t>(res.detections.size()), max_detections);
    for (int32_t i = 0; i < count; ++i) {
        out_detections[i] = res.detections[i];
    }
    return count;
}
#endif

} // extern "C"
