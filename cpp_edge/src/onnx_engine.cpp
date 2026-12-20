#include "onnx_engine.hpp"

#ifdef MAWNA_HAS_ONNXRUNTIME
#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace mawna {

namespace {

#ifdef _WIN32
std::wstring to_wide(const std::string& s) {
    if (s.empty()) return L"";
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring out(len - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), len);
    return out;
}
#endif

double elapsed_ms(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

} // namespace

OnnxYoloEngine::OnnxYoloEngine(const std::string& model_path, int32_t num_threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "mawna_edge"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    session_opts_.SetIntraOpNumThreads(std::max(1, num_threads));
    session_opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
    std::wstring wpath = to_wide(model_path);
    session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), session_opts_);
#else
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_opts_);
#endif

    Ort::AllocatorWithDefaultOptions allocator;
    auto in_name = session_->GetInputNameAllocated(0, allocator);
    auto out_name = session_->GetOutputNameAllocated(0, allocator);
    input_name_ = in_name.get();
    output_name_ = out_name.get();
}

YoloInferResult OnnxYoloEngine::infer_bgr(
    const uint8_t* bgr_data,
    int32_t width,
    int32_t height,
    int32_t input_size,
    float conf_thresh,
    float iou_thresh
) {
    YoloInferResult res;
    const size_t tensor_elems = static_cast<size_t>(3) * input_size * input_size;
    if (input_buffer_.size() != tensor_elems) {
        input_buffer_.resize(tensor_elems);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const LetterboxMeta meta = letterbox_bgr_to_nchw(
        bgr_data, width, height, input_size, input_buffer_.data()
    );
    const auto t1 = std::chrono::steady_clock::now();

    const int64_t input_shape[4] = {1, 3, input_size, input_size};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_, input_buffer_.data(), tensor_elems, input_shape, 4
    );

    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    auto output_tensors = session_->Run(
        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1
    );
    const auto t2 = std::chrono::steady_clock::now();

    const auto type_info = output_tensors[0].GetTensorTypeAndShapeInfo();
    const auto out_shape = type_info.GetShape();
    const float* out_data = output_tensors[0].GetTensorData<float>();

    // Expected YOLOv8 shape: [1, 4 + num_classes, num_anchors]
    if (out_shape.size() == 3 && out_shape[1] > 4) {
        const int32_t num_classes = static_cast<int32_t>(out_shape[1] - 4);
        const int32_t num_anchors = static_cast<int32_t>(out_shape[2]);
        res.detections = decode_yolov8_and_nms(
            out_data, num_classes, num_anchors, conf_thresh, iou_thresh, meta
        );
    }
    const auto t3 = std::chrono::steady_clock::now();

    res.preprocess_ms = elapsed_ms(t0, t1);
    res.infer_ms = elapsed_ms(t1, t2);
    res.postprocess_ms = elapsed_ms(t2, t3);
    return res;
}

LatencyStats OnnxYoloEngine::benchmark_bgr(
    const uint8_t* bgr_data,
    int32_t width,
    int32_t height,
    int32_t input_size,
    int32_t warmup_runs,
    int32_t timed_runs
) {
    for (int32_t i = 0; i < warmup_runs; ++i) {
        infer_bgr(bgr_data, width, height, input_size);
    }

    std::vector<double> latencies;
    latencies.reserve(std::max(1, timed_runs));
    for (int32_t i = 0; i < timed_runs; ++i) {
        const auto r = infer_bgr(bgr_data, width, height, input_size);
        latencies.push_back(r.preprocess_ms + r.infer_ms + r.postprocess_ms);
    }

    std::sort(latencies.begin(), latencies.end());
    const double sum = std::accumulate(latencies.begin(), latencies.end(), 0.0);
    const double mean = sum / static_cast<double>(latencies.size());
    const size_t p50_idx = latencies.size() / 2;
    const size_t p95_idx = std::min(latencies.size() - 1, static_cast<size_t>(0.95 * latencies.size()));

    LatencyStats stats;
    stats.min_ms = latencies.front();
    stats.mean_ms = mean;
    stats.p50_ms = latencies[p50_idx];
    stats.p95_ms = latencies[p95_idx];
    stats.max_ms = latencies.back();
    stats.fps = mean > 0.0 ? (1000.0 / mean) : 0.0;
    return stats;
}

} // namespace mawna
#endif
