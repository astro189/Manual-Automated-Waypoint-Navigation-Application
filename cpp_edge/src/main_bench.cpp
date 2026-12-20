#include "mawna_core.hpp"
#include "onnx_engine.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::vector<mawna::AStarNodeInput> build_synthetic_grid(int32_t rows, int32_t cols) {
    std::vector<mawna::AStarNodeInput> nodes(rows * cols);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
            const int32_t id = r * cols + c;
            auto& n = nodes[id];
            n.cx = static_cast<float>(c * 32 + 16);
            n.cy = static_cast<float>(r * 32 + 16);
            n.edge_score = (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) ? 1000.0f : 1.0f;
            n.dynamic_penalty = 0.0f;
            n.blocked = (r >= 8 && r <= 14 && c == 14) ? 1 : 0;
            n.neighbor_count = 0;
            if (c + 1 < cols) { n.neighbor_ids[n.neighbor_count] = r * cols + (c + 1); n.neighbor_dirs[n.neighbor_count++] = 'R'; }
            if (c - 1 >= 0)   { n.neighbor_ids[n.neighbor_count] = r * cols + (c - 1); n.neighbor_dirs[n.neighbor_count++] = 'L'; }
            if (r + 1 < rows) { n.neighbor_ids[n.neighbor_count] = (r + 1) * cols + c; n.neighbor_dirs[n.neighbor_count++] = 'B'; }
            if (r - 1 >= 0)   { n.neighbor_ids[n.neighbor_count] = (r - 1) * cols + c; n.neighbor_dirs[n.neighbor_count++] = 'F'; }
        }
    }
    return nodes;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string input_bin;
    std::string out_json;
    int32_t width = 640;
    int32_t height = 480;
    int32_t warmup = 3;
    int32_t runs = 15;
    int32_t threads = 4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--input-bin" && i + 1 < argc) input_bin = argv[++i];
        else if (arg == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (arg == "--width" && i + 1 < argc) width = std::stoi(argv[++i]);
        else if (arg == "--height" && i + 1 < argc) height = std::stoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (arg == "--runs" && i + 1 < argc) runs = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }

    // 1. C++17 A* benchmark (25x32 = 800 cells, comparable to MAWNA Final_Map1)
    auto grid = build_synthetic_grid(25, 32);
    const auto t_a0 = std::chrono::steady_clock::now();
    mawna::AStarResult astar_res;
    for (int i = 0; i < 100; ++i) {
        astar_res = mawna::run_turn_penalized_astar(grid, 0, 25 * 32 - 1, 1.5f);
    }
    const auto t_a1 = std::chrono::steady_clock::now();
    const double astar_ms = std::chrono::duration<double, std::milli>(t_a1 - t_a0).count() / 100.0;

    std::cout << "[C++17 A*] path_len=" << astar_res.path_ids.size()
              << " expanded=" << astar_res.expanded_nodes
              << " mean_ms=" << std::fixed << std::setprecision(3) << astar_ms << "\n";

    double ort_min = 0.0, ort_mean = 0.0, ort_p50 = 0.0, ort_p95 = 0.0, ort_fps = 0.0;
    int32_t det_count = 0;
    bool ort_executed = false;

#ifdef MAWNA_HAS_ONNXRUNTIME
    if (!model_path.empty()) {
        std::vector<uint8_t> bgr(static_cast<size_t>(width) * height * 3, 128);
        if (!input_bin.empty()) {
            std::ifstream ifs(input_bin, std::ios::binary);
            if (ifs) {
                ifs.read(reinterpret_cast<char*>(bgr.data()), bgr.size());
            }
        }
        mawna::OnnxYoloEngine engine(model_path, threads);
        const auto single = engine.infer_bgr(bgr.data(), width, height, 640, 0.25f, 0.45f);
        det_count = static_cast<int32_t>(single.detections.size());
        const auto stats = engine.benchmark_bgr(bgr.data(), width, height, 640, warmup, runs);
        ort_min = stats.min_ms;
        ort_mean = stats.mean_ms;
        ort_p50 = stats.p50_ms;
        ort_p95 = stats.p95_ms;
        ort_fps = stats.fps;
        ort_executed = true;

        std::cout << "[C++17 ORT] model=" << model_path
                  << " dets=" << det_count
                  << " mean_ms=" << ort_mean
                  << " p50_ms=" << ort_p50
                  << " p95_ms=" << ort_p95
                  << " fps=" << ort_fps << "\n";
    }
#else
    std::cout << "[C++17 ORT] Built without ONNX Runtime backend.\n";
#endif

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n"
            << "  \"astar_path_len\": " << astar_res.path_ids.size() << ",\n"
            << "  \"astar_expanded_nodes\": " << astar_res.expanded_nodes << ",\n"
            << "  \"astar_mean_ms\": " << std::fixed << std::setprecision(4) << astar_ms << ",\n"
            << "  \"ort_executed\": " << (ort_executed ? "true" : "false") << ",\n"
            << "  \"ort_detections\": " << det_count << ",\n"
            << "  \"ort_min_ms\": " << ort_min << ",\n"
            << "  \"ort_mean_ms\": " << ort_mean << ",\n"
            << "  \"ort_p50_ms\": " << ort_p50 << ",\n"
            << "  \"ort_p95_ms\": " << ort_p95 << ",\n"
            << "  \"ort_fps\": " << ort_fps << "\n"
            << "}\n";
    }
    return 0;
}
