#pragma once

#include "mawna_core.hpp"

#ifdef MAWNA_HAS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <string>
#include <vector>

namespace mawna {

struct YoloInferResult {
    std::vector<Detection> detections;
    double preprocess_ms = 0.0;
    double infer_ms = 0.0;
    double postprocess_ms = 0.0;
};

struct LatencyStats {
    double min_ms = 0.0;
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
    double fps = 0.0;
};

class MAWNA_API OnnxYoloEngine {
public:
    OnnxYoloEngine(const std::string& model_path, int32_t num_threads = 4);

    YoloInferResult infer_bgr(
        const uint8_t* bgr_data,
        int32_t width,
        int32_t height,
        int32_t input_size = 640,
        float conf_thresh = 0.25f,
        float iou_thresh = 0.45f
    );

    LatencyStats benchmark_bgr(
        const uint8_t* bgr_data,
        int32_t width,
        int32_t height,
        int32_t input_size = 640,
        int32_t warmup_runs = 5,
        int32_t timed_runs = 20
    );

    const std::string& input_name() const { return input_name_; }
    const std::string& output_name() const { return output_name_; }

private:
    Ort::Env env_;
    Ort::SessionOptions session_opts_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_info_;
    std::string input_name_;
    std::string output_name_;
    std::vector<float> input_buffer_;
};

} // namespace mawna
#endif
