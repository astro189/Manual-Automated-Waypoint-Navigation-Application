# MAWNA Path Planner Comparative Analysis: Regular vs. MAWNA

Compares standard unweighted implementations (**Regular A\***, **Regular D\* Lite**) against MAWNA's turn-penalized, collision-aware implementations (**MAWNA A\***, **MAWNA D\* Lite**).

## 1. Scenario A: Static Top-Down Map (`Photos/Final_Map1.png`)

| Planner | Path Cells | 90° Turns | Wall-Adj Cells | Collision Halo Cells | Expanded Nodes | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular A* | 52 | 6 | 29 | 33 | 329 | 0.91 |
| MAWNA A* | 54 | 5 | 7 | 14 | 190 | 0.94 |
| Regular D* Lite | 52 | 4 | 30 | 34 | 176 | 3.89 |
| MAWNA D* Lite | 54 | 3 | 7 | 13 | 503 | 5.45 |

![Scenario A 4-Way Paths](planner_4way_paths_scenario_a.png)

## 2. Scenario B: Dynamic Mid-Path Hazard + Step-Advance Replan (`Final_Map1.png`)

| Planner | Path Cells | 90° Turns | Wall-Adj Cells | Collision Halo Cells | Expanded Nodes | Latency (ms) | Min Hazard Clearance (px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular A* | 44 | 8 | 29 | 35 | 174 | 0.93 | 163.3 |
| MAWNA A* | 44 | 6 | 17 | 18 | 468 | 1.53 | 163.7 |
| Regular D* Lite | 44 | 8 | 29 | 35 | 65 | 1.80 | 163.3 |
| MAWNA D* Lite | 44 | 8 | 10 | 16 | 394 | 5.23 | 163.7 |

![Scenario B 4-Way Dynamic Replan Paths](planner_4way_paths_scenario_b.png)

## 3. Scenario C: Synthetic Wide-Corridor Slalom Grid (`18x24`)

| Planner | Path Cells | 90° Turns | Wall-Adj Cells | Collision Halo Cells | Expanded Nodes | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular A* | 41 | 3 | 19 | 20 | 408 | 0.73 |
| MAWNA A* | 41 | 3 | 4 | 5 | 388 | 0.98 |
| Regular D* Lite | 41 | 1 | 41 | 41 | 408 | 8.11 |
| MAWNA D* Lite | 41 | 3 | 4 | 5 | 257 | 3.27 |

![Scenario C 4-Way Slalom Paths](planner_4way_paths_scenario_c.png)

## 4. Unified Metrics Chart (Scenarios A, B, and C)

![Planner Metrics Across All Scenarios](planner_metrics_chart.png)
