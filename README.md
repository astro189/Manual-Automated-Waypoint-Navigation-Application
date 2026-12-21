# Motion-Aware Waypoint Navigation & Avoidance
<h4>What is MAWNA ?</h4>

<p>MAWNA is an end-to-end path-planning system developed for mobile-robot to navigate safely around static and dynamic obstacles. It uses a built in vision-module to detect and track hazards in real time, then maps those hazards onto a grid costmap to compute smooth, collision-aware routes. It also includes benchmarking tools, an interactive Planner Studio for live algorithm comparisons and testing.</p>

---

## Phase-3: Embedded Edge Vision, Model Optimization & C++17 Inference

Phase-3 upgrades MAWNA from static grid-map navigation into an end-to-end **Embedded Edge AI & Safety-Critical Vision Pipeline** combining quantized deep learning perception, multi-object safety tracking, edge privacy redaction, dynamic **A\*** and **D\* Lite** re-planning, and a compiled **C++17 + CMake + ONNX Runtime** inference core.

https://github.com/user-attachments/assets/679d7155-df86-4365-9b0c-66277a3d14b7

### System Architecture

```mermaid
flowchart LR
    V["Camera / Video / Map Frame"] --> P["OpenCV Preprocessing & Undistort"]
    P --> D["Edge Detector (YOLOv8n INT8 via C++17 ORT / Python ORT)"]
    P --> C["SafetyZoneCNN INT8 Patch Classifier"]
    P --> A["ArUco Pose & Homography Mapping"]
    D --> T["IoU + EMA Velocity Tracker & Corridor Risk Scorer"]
    T --> PR["Edge Privacy Blur + JSONL Telemetry"]
    T --> CM["Dynamic Occupancy & Safety Costmap"]
    C --> CM
    A --> CM
    CM --> PL["Turn-Penalized Dynamic A* (Python / C++17 mawna_core.dll)"]
    PL --> OUT["Annotated Video/Frames + Re-Route Visuals + Benchmarks"]
```

### Key Capabilities Added

1. **Model Pruning, ONNX Export & INT8 Quantization**
   - **YOLO Optimization (`model_optimizer.py`)**: **Dynamic INT8 quantization** (`3.33 MB`, `3.67x` smaller than FP32 ONNX) and **Static QDQ INT8 quantization** and excluding box-decoding DFL head nodes to preserve bounding-box fidelity.
   - **Custom Depthwise-Separable `SafetyZoneCNN`**: Compact 4-class patch classifier (`free_corridor`, `static_obstacle`, `hazard`, `stop_zone`) compressed with **35% structured + L1 unstructured pruning + recovery fine-tuning**, exported to ONNX, and quantized to **INT8 QDQ** (`0.026 MB`).

2. **Real-Time Perception and Tracking**
   - **Velocity Tracker & Corridor Risk Scoring**: Assigns persistent track IDs, estimates frame-to-frame motion, and flags `NOMINAL`, `CAUTION_SLOW`, `CAUTION_STOP_SIGN`, and `HAZARD_REROUTE` states.
   
   - **Vision-Driven Dynamic Re-Planning**: Projects detected hazards onto MAWNA's grid with hard-block and radial safety-halo penalties, supporting both **Turn-Penalized Dynamic Weighted A\*** (`--planner astar`) and **Incremental State-Augmented D\* Lite** (`--planner dstar`).

---

### Local CPU Benchmark Results

Measured locally on Raspberry pi 5

#### YOLO Object Detection (`640x640`)
| Variant | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Cosine vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime FP32 | 12.23 | 38.87 | 38.60 | 41.07 | 25.73 | 1.00000 |
| ONNX Runtime INT8 (Dynamic) | 3.33 | 42.65 | 42.75 | 45.39 | 23.44 | 0.99936 |
| ONNX Runtime INT8 (Static QDQ) | 3.36 | 38.95 | 38.68 | 40.62 | 25.67 | 0.99884 |
| C++17 ORT INT8 (`mawna_edge_bench`) | 3.33 | 49.12 | 47.73 | 60.73 | 20.36 | — |

---

### Planner Comparative Analysis: Regular vs. MAWNA (`--mode compare-planners`)

Compares standard unweighted **Regular A\*** and **Regular D\* Lite** against MAWNA's turn-penalized, collision-aware **MAWNA A\*** and **MAWNA D\* Lite**:

| Planner | Path Cells | 90° Turns | Wall-Adj Cells | Collision Halo Cells | Expanded Nodes | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular A* | 52 | 6 | 29 | 33 | 329 | 0.91 |
| **MAWNA A\*** | 54 | **5** | **7** | **14** | **190** | **0.93** |
| Regular D* Lite | 52 | 4 | 30 | 34 | 176 | 4.06 |
| **MAWNA D\* Lite** | 54 | **3** | **7** | **13** | 503 | **5.56** |

- **Collision Avoidance**: MAWNA's A\* and  D\* Lite cut wall/corner-adjacent path cells by **~76%** (`29/30` $\rightarrow$ `7`).
- **Reduced 90° Turns**: Turn penalties lower 90° turns (`6` $\rightarrow$ `5` for A\*, `4` $\rightarrow$ `3` for D\* Lite), reducing stop-and-pivot maneuvers for differential-drive hardware.

| Scenario A: Static Map | Scenario B: Dynamic Mid-Path Replan on Hazards |
| :---: | :---: |
| ![Scenario A Paths](Readme_files/Phase-3/planner_4way_paths_scenario_a.png) | ![Scenario B Dynamic Replan](Readme_files/Phase-3/planner_4way_paths_scenario_b.png) |

| Scenario C: Synthetic Slalom Grid (`18x24`) | Unified Metrics (Scenarios A, B & C) |
| :---: | :---: |
| ![Scenario C Slalom Paths](Readme_files/Phase-3/planner_4way_paths_scenario_c.png) | ![Planner Metrics Chart](Readme_files/Phase-3/planner_metrics_chart.png) |

---

### Quick Start & Simple Test Commands

> For a full list of CLI flags, C++ build options, and module parameters, see [CONFIGURATION.md](CONFIGURATION.md).

```powershell
# 1. Setup (one-time): create .venv and install dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Run automated test suite
.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v

# 3. Run full pipeline (optimize + vision-nav + C++ benchmarks)
.\.venv\Scripts\python.exe run_pipeline.py --mode all

# 4. Run on a custom video or webcam with live display (q to quit, SPACE to pause)
.\.venv\Scripts\python.exe run_pipeline.py --mode video --video videos/First-person-view.mp4 --show
.\.venv\Scripts\python.exe run_pipeline.py --mode video --video 0 --show

# 5. Switch planner between A* (default) and D* Lite, or run 4-way planner comparison
.\.venv\Scripts\python.exe run_pipeline.py --mode vision-nav --planner dstar
.\.venv\Scripts\python.exe run_pipeline.py --mode compare-planners

# 6. Launch the interactive Path Planner Studio (Dynamic Obstacles, 2-Algo Compare Mode & Map Builder)
.\.venv\Scripts\python.exe interactive_planner.py

# 7. Launch standalone interactive Pygame D* Lite grid demo
.\.venv\Scripts\python.exe "D STAR/D_Star.py"
```

#### Optional: Rebuild C++17 ONNX Runtime Engine
```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_onnxruntime.ps1
cmake -S cpp_edge -B cpp_edge/build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DENABLE_ONNXRUNTIME=ON
cmake --build cpp_edge/build -j 4
```

<h2>Phase-2: Turn-penalized-collision aware path planning and PD Control</h2>

My aim is to force the algorithm to go for simpler parallel paths and prefer open spaces over narrow paths to further cut down the risk of collision. This is what we try and achieve in this phase.
<br>
<p>There are 3 things we would like to achieve</p>

<li>Introduce collision awareness</li>
<li>Prioriatize parallel motion</li>
<li>Goal-driven planning</li>

<h3>Improving the path planning approach</h3>

<h4>1) Collision Awareness</h4>
<p>The idea is to penalize the edge and corner nodes allowing for a added degree of safety from collisions, narrow pathways and sharp turns.</p>
<p align="center"><img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/Corner_and_Edges.png" alt="Custom Map" width="400"></p>
<p align="center"><b>Edges and Corners</b></p>

<div align="center" style="display: flex; justify-content: space-between;">
        <table>
           <tr>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/Without_colision_aware.png" alt="Custom Map" width="400">
               <p><b>Origianl A*</b></p>
             </td>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/With_collision_aware.png" alt="Cells Detected" width="400">
               <p><b>Collision Aware</b></p>
             </td>
           </tr>
      </table>
  </div>
  
<h4>2) Parallel Motion</h4>
<p>By prioriatizing parallel motion we want to encourage horizontal/vertical movements, reducing turns and smoothing out the uncessary zig-zag portions that occur in the original algorithm due to the heuristic.The turn regularization is achieved by penalizing it based on its degree of rotation and adding it to the path cost of the node.</p>

<div align="center" style="display: flex; justify-content: space-between;">
        <table>
           <tr>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/zig_zag.png" alt="Custom Map" width="400">
               <p><b>Zig-Zag Path</b></p>
             </td>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/Turn_penalized.png" alt="Cells Detected" width="400">
               <p><b>Smoothened Path</b></p>
             </td>
           </tr>
      </table>
  </div>

<h4>3)Dynamic Weighted A*</h4>
<p>The idea behind dynamic weighted A* follows from weight A* to decrease the number of node expansions through a greedy approach by increasing the heuristics effect over g(n), thus expanding nodes that are closer to the goal. Since weighted-A* follows a greedy approach in some cases it might expand more number of nodes than A* if the relation between h(n) and g(n) is not strong enough. To overcome this a dynamic weigted approach was developed where using the original evaluation function seemed to be more suitable in the initial stages of the search and switch to a weighted function as we reached near the goal node.</p>

<div align="center" style="display: flex; justify-content: space-between;">
        <table>
           <tr>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/A_Star_output.png" alt="Cells Detected" width="400">
               <p><b>Original A* (Expansions:149)</b></p>
             </td>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/weigted_astar_output.png" alt="Cells Detected" width="400">
               <p><b>Weighted A* (Expansions:152)</b></p>
             </td>
            <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/Dynamic_Weigthed_Astar.png" alt="Cells Detected" width="400">
               <p><b>Dynamic Weighted A* (Expansions:133)</b></p>
             </td>
           </tr>
      </table>
  </div>

<h3>Proportional-Differential Control</h3>

https://github.com/user-attachments/assets/4cb07e5e-bbca-4084-b9be-caf9f1900815

<p>PID is a widely used feedback-control algorithm for error correction in various feilds including robotics, the algorithm takes a setpoint and tries to minimize the difference between the feedback received from the sensors and the setpoint.

<b><hr>
<h2>Phase-1: A basic implementation of the idea</h2>

https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/assets/97799598/c8de8386-fb8a-4612-b30e-4beb85b01515
