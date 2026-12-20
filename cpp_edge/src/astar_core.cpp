#include "mawna_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <vector>

namespace mawna {

namespace {

inline float turn_cost(char current_dir, char neighbor_dir, float step_cost = 116.0f) {
    float turn = 0.0f;
    if (current_dir == neighbor_dir) {
        turn = 0.0f;
    } else if (current_dir == 'F' || current_dir == 'B') {
        turn = (neighbor_dir == 'L' || neighbor_dir == 'R') ? 500.0f : 1000.0f;
    } else if (current_dir == 'L' || current_dir == 'R') {
        turn = (neighbor_dir == 'F' || neighbor_dir == 'B') ? 500.0f : 1000.0f;
    }
    return turn + step_cost;
}

struct QueueItem {
    float f_score;
    int32_t tie_id;
    int32_t node_id;
    char dir;

    bool operator>(const QueueItem& other) const {
        if (f_score != other.f_score) return f_score > other.f_score;
        return tie_id > other.tie_id;
    }
};

} // namespace

AStarResult run_turn_penalized_astar(
    const std::vector<AStarNodeInput>& nodes,
    int32_t start_id,
    int32_t goal_id,
    float weight
) {
    AStarResult result;
    const int32_t n = static_cast<int32_t>(nodes.size());
    if (n <= 0 || start_id < 0 || start_id >= n || goal_id < 0 || goal_id >= n) {
        return result;
    }

    const float gx = nodes[goal_id].cx;
    const float gy = nodes[goal_id].cy;
    std::vector<float> hue(n, 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        hue[i] = std::abs(nodes[i].cx - gx) + std::abs(nodes[i].cy - gy);
    }

    constexpr float kInf = std::numeric_limits<float>::infinity();
    std::vector<float> g_score(n, kInf);
    std::vector<int32_t> came_from(n, -1);
    std::vector<uint8_t> in_open(n, 0);

    g_score[start_id] = 0.0f;
    in_open[start_id] = 1;

    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> open_pq;
    int32_t count = 0;
    open_pq.push(QueueItem{hue[start_id], count, start_id, 'F'});

    bool reached = false;
    while (!open_pq.empty()) {
        const QueueItem cur = open_pq.top();
        open_pq.pop();
        in_open[cur.node_id] = 0;
        result.expanded_nodes += 1;

        if (cur.node_id == goal_id) {
            reached = true;
            break;
        }

        const auto& node = nodes[cur.node_id];
        const int32_t deg = std::min<int32_t>(node.neighbor_count, 4);
        for (int32_t k = 0; k < deg; ++k) {
            const int32_t nb_id = node.neighbor_ids[k];
            const char nb_dir = node.neighbor_dirs[k];
            if (nb_id < 0 || nb_id >= n || nodes[nb_id].blocked) continue;

            const float step = turn_cost(cur.dir, nb_dir) + nodes[nb_id].dynamic_penalty;
            const float tentative_g = g_score[cur.node_id] + step;
            if (tentative_g < g_score[nb_id]) {
                came_from[nb_id] = cur.node_id;
                g_score[nb_id] = tentative_g;

                float f_val = 0.0f;
                if (tentative_g < hue[nb_id]) {
                    f_val = tentative_g + hue[nb_id] + nodes[nb_id].edge_score;
                } else {
                    f_val = (tentative_g + (2.0f * weight - 1.0f) * hue[nb_id]) / weight + nodes[nb_id].edge_score;
                }

                if (!in_open[nb_id]) {
                    ++count;
                    open_pq.push(QueueItem{f_val, count, nb_id, nb_dir});
                    in_open[nb_id] = 1;
                }
            }
        }
    }

    if (reached || came_from[goal_id] != -1 || start_id == goal_id) {
        int32_t cur = goal_id;
        while (cur != -1) {
            result.path_ids.push_back(cur);
            if (cur == start_id) break;
            cur = came_from[cur];
        }
        std::reverse(result.path_ids.begin(), result.path_ids.end());
        result.total_cost = g_score[goal_id];
    } else {
        result.total_cost = kInf;
    }

    return result;
}

} // namespace mawna
