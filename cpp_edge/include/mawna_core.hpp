#pragma once

#include <cstdint>
#include <vector>

#ifdef _WIN32
  #ifdef MAWNA_CORE_EXPORTS
    #define MAWNA_API __declspec(dllexport)
  #else
    #define MAWNA_API __declspec(dllimport)
  #endif
#else
  #define MAWNA_API
#endif

namespace mawna {

struct Detection {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int32_t class_id;
};

struct LetterboxMeta {
    float scale;
    int32_t pad_x;
    int32_t pad_y;
    int32_t src_w;
    int32_t src_h;
    int32_t dst_size;
};

struct AStarNodeInput {
    float cx;
    float cy;
    float edge_score;
    float dynamic_penalty;
    int32_t blocked;
    int32_t neighbor_count;
    int32_t neighbor_ids[4];
    char neighbor_dirs[4]; // 'F', 'B', 'L', 'R'
};

struct AStarResult {
    std::vector<int32_t> path_ids;
    int32_t expanded_nodes = 0;
    float total_cost = 0.0f;
};

// Preprocessing: BGR HWC uint8 -> RGB NCHW float32 [0,1] letterboxed to dst_size x dst_size
MAWNA_API LetterboxMeta letterbox_bgr_to_nchw(
    const uint8_t* src_bgr,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_size,
    float* dst_nchw
);

// Postprocessing: Decode YOLOv8 [1, 4+num_classes, num_anchors] & apply class-aware NMS
MAWNA_API std::vector<Detection> decode_yolov8_and_nms(
    const float* raw_output,
    int32_t num_classes,
    int32_t num_anchors,
    float conf_thresh,
    float iou_thresh,
    const LetterboxMeta& meta
);

// Turn-penalized dynamic weighted A* matching MAWNA Phase-2/3 kinematics
MAWNA_API AStarResult run_turn_penalized_astar(
    const std::vector<AStarNodeInput>& nodes,
    int32_t start_id,
    int32_t goal_id,
    float weight = 1.5f
);

} // namespace mawna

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
);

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
);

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
);

#ifdef MAWNA_HAS_ONNXRUNTIME
MAWNA_API void* mawna_ort_create(const char* model_path, int32_t num_threads);
MAWNA_API void mawna_ort_destroy(void* handle);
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
);
#endif

} // extern "C"
