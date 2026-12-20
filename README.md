# Manual-Automated-Waypoint-Navigation-Application
<h4>What is MAWNA ?</h4>
<p>It provides a generalized Automated or Manual waypoint navigation system which involves allowing any robotic system to navigate autonomously within an environment by following the waypoints present in its generated path, Avoiding collision and coordinating with other systems in its environment for safe navigation.</p>

<h2>Phase-III: Proportional Integral and Differential Control</h2>

https://github.com/user-attachments/assets/4cb07e5e-bbca-4084-b9be-caf9f1900815

<p>PID is a widely used feedback-control algorithm for error correction in various feilds including robotics, the algorithm takes a setpoint and tries to minimize the difference between the feedback received from the sensors and the setpoint it works on three principle:
<h3>Propotional</h3>
        <p>The proportional control refers to fixed decrement in the error per feedback loop. It is characterized by the term <b>Kp</b> where a larger value of Kp indicates a larger error correction per                 iteration
        </p>
        <p align="center">
          P = Kp * e(t)
        </p>
        
<h3>Differential</h3>
        <p>The differential term is used to control the rate of error correction which enables us to take larger correction steps at the beginning and slow down as we reach near the setpoint. It is represented              by <b>Kd</b></p>
        <p align="center">
          D = Kd * de(t)/dt
        </p>
<h3>Integral</h3>
        <p>Even on reaching near the setpoint some constant residual can still be left called as the steady state error, the integral term mitigates this error. <b>Ki</b> is used to represent the integral term</p>
        <p align="center">
          I = Ki * ∫ e(τ) dτ
        </p>

The PID control output `u(t)` is given by the sum of the proportional, integral, and derivative components:

<p align="center">
  u(t) = Kp * e(t) + Ki * ∫ e(τ) dτ + Kd * de(t)/dt
</p>
</p>
<br>
<p>
        The PID control is integrated into MAWNA to achieve linear motion and accurate angular turns. A demostration of the PID integration on a robotic system can be seen below.
</p>




<h2>Phase-II: Improving A star</h2>
My aim is to force the algorithm to go for simpler parallel paths and prefer open spaces over narrow paths to further cut down the risk of collision. This is what we try and achieve in this phase.
<br>
<p>There are 3 things we would like to achieve</p>

<li>Introduce collision awareness</li>
<li>Prioriatize parallel motion</li>
<li>Improve the initial a star algorithm</li>

<h3>1) Collision Awareness</h3>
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
  
<h3>2) Parallel Motion</h3>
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

<h3>3) Improved A star</h3>
<p>The final improvement we want to gain is to reduce the number of nodes to be expanded inorder to find the sub-optimal path. To do so, we majorly experimented with two algorithms.</p>
<li>Weighted A star</li>
<li>Dynamic weighted A star</li>

<h4>Weighted A star</h4>
<p>The idea behind weighted A star is to decrease the number of node expansions through a greedy approach by increasing the heuristics effect over g(n), thus expanding nodes that are closer to the goal. It assumes a constant weight w (w>1). Weighted A star can be considered to lie in between A star and Greedy Best First Search, it also allows us to swicth from in between BFS, Weighted A star and Dijsktra’s algorithm. In some cases it can reduce the number of expansions by 40-45%</p>

<div align="center" style="display: flex; justify-content: space-between;">
        <table>
           <tr>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/Astar_Expansion.png" alt="Cells Detected" width="400">
               <p><b>Original A* (Expansions:258)</b></p>
             </td>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Phase-2/Weigted_A_star_expansions.png" alt="Cells Detected" width="400">
               <p><b>Weighted A* (Expansions:152)</b></p>
             </td>
           </tr>
      </table>
  </div>

<h4>Dynamic weighted A star</h4>
<p>There were a few problems noticed with the orginal algortihm, majorly that since it does follow a greedy approach in some cases it might expand more number of nodes than A star if the relation between h(n) and g(n) is not strong enough. To overcome this a dynamic weigted approach was developed where using the original evaluation function seemed to be more suitable in the initial stages of the search and switch to a weighted function as we reached near the goal node. This acts as a balanced approach in between the two and though it might expand a few more nodes than the weighted a star in some cases, it never expands more than the original.</p>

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

The above mentioned methods significantly improve the over all perfromance as well as the paths found by the algorithm
<b><hr>
<h2>Phase-I: A basic implementation of the idea</h2>

https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/assets/97799598/c8de8386-fb8a-4612-b30e-4beb85b01515

<h3>Components of Phase-I</h3>
<li>A Simple Robotic System</li>
<li>Basic implementation of the Path finding algorithm</li>
<li>Set up a Coordinate mapping and Transformation system</li>
<li>Establish a communication in between the Software and Hardware</li>

<H4>1. The robotic system</H4>
<p>We currently work with a relatively simple 4-wheel drive bot working with the following components</p>
<li>Metal Chassis</li>
<li>L298n Motor Driver</li>
<li>4 Hobby Gear motor</li>
<li>12V LIPO Battery Pack</li>
<br>
 <div align="center" style="display: flex; justify-content: space-between;">
        <table>
           <tr>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/IMG20231216015212.jpg" alt="Bot image 1" width="300">
             </td>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/IMG20231216015219.jpg" alt="Bot Image 2" width="300">
             </td>
           </tr>
      </table>
  </div>
  
<h4>2. Path finding algorithm</h4>

<p>I plan on using the A star path find algorithm for this project with a optimized heuristic cost for indoor navigation. In this phase our only goal is to implement the path finding algorithm and get it working on our custom maps. There are two sub components to get it working</p>
<h5>1) Defining the Custom Maps</h5>
<p>To define a map for the indoor navigation system we need to have two elements</p>
<li>The space in which the AI agent is allowed to move</li> 
<li>The obstacles that the agent needs to avoid.</li>
<br>
<p>To do so we use a grid based system in which the entire area map is divided into cells, we then utilize contour detection for identifyting each cell of the grid, the black grid lines along with the white background makes this process a lot easier. Once the contours have been found we go on to get the coordinates of each cell. This solves both of our above problems at once as the obstacles are completely black thus their contours are not identified and the open space is defined by the identified cells</p>

<div align="center" style="display: flex; justify-content: space-between;">
        <table>
           <tr>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Photos/Final_Map1.png" alt="Custom Map" width="400">
               <p><b>Custom Map</b></p>
             </td>
             <td align="center">
               <img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/Detected%20Map.png" alt="Cells Detected" width="400">
               <p><b>Detected Cells</b></p>
             </td>
           </tr>
      </table>
  </div>


<h5>2) A star algorithm</h5>
<p>Once the map has been defined, the obstacles marked and the possible traversal coordinates received we start to execute our path finding algorithm. The A star path find algorithm is a very popular informed searching based algorithm where we define our problem as a solution searching problem along with the search space in which the AI agent traverses for finding the solution</p>
<p><b>1)</b> We start by creating a graph of all the possible nodes in the search space</p>
<p><b>2)</b> Next we maintain two lists called the Open and the Closed list. The open list consist of all the nodes that haven't been explored by the agent yet and the closed list consit of all nodes which have been explored. We initialize the open list with the starting node of the graph</p>
<p><b>3)</b> Each node is evaluated based on it evaluation cost criteria which in the case of A star is given as the sum of the heuristic cost and the payth cost. Since our current goal is just a basic implemntation of the algorithm we begin with a relatively simple heuristic as the <b>Manhattan distance</b></p>
<p><b>4)</b> With the nodes defined and the evaluation criteria established we can begin our traversal uptil we meet the termination criteria. For each node we only consider cardinal movement ignoring any kind of diagnol movement and decreasing the overall complexity of the system</p>

<p>The algorithm then finds the sub-optimal route inbetween the start and the goal node</p>
 <p align="center"><img src="https://github.com/astro189/Manual-Automated-Waypoint-Navigation-Application/blob/main/Readme_files/output.png" alt="Path" width="400"></p>
 <p align="center"><b>Sub-Optimal Path</b></p>

<p>The initial node for the the algorithm is defined by identifying the location of the aruco marker in the map.</p>

<h4>3. Coordinate Mapping and Transformation sytem</h4>
<P>The optimal path returned by the algorithm refers to the coordinates in pixels according to the size of the image, our next aim is to convert it into a valid set of real-world coordinates to pass to our robotic system for traversal. To do so we currently use a simple homography transformation by implementing a transformation matrix taking into consideration a set of point from both the real world as well as the image plane.</P>
<p>Once the transformation matrix is calculated we can use the homography transformation for converting our path coordinates in the image to the real world. I do plan on implementing a much more sophisticated system in the later phases, but the discussed approach works currently for simpler scenarios.</P>
<p>By getting a sense of the average speed of the bot we can calculate the time interval for moving from one coordinate to another thus allowing us to traverse in real world</p>

<h4>4. Establish Communication</h4>

<p>This is where the Wifi-Module comes into the picture. We use a ESP 8266 NodeMCU wifi module for establishing a wireless connection with the robotic system over a local IP Address.</p>
<p>The real world transformed coordinates are converted to commands and passed to the NodeMCU along with the time for which each command should be executed. The NodeMCU then executes the Arduino script which controls the components of the robotic system based on the received coordinates. This approach is also subject to change in the future phases as a much more robust system is required for a better real time tracking of the system coordinates.</p>


---

## Phase-3: Embedded Edge Vision, Model Optimization & C++17 Inference

Phase-3 upgrades MAWNA from static grid-map navigation into an end-to-end **Embedded Edge AI & Safety-Critical Vision Pipeline** combining quantized deep learning perception, multi-object safety tracking, edge privacy redaction, dynamic **A\*** and **D\* Lite** re-planning, and a compiled **C++17 + CMake + ONNX Runtime** inference core.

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

1. **Model Pruning, ONNX Export & INT8 Quantization (`mawna/edge_models/`)**
   - **YOLOv8n Optimization (`model_optimizer.py`)**: Exports `yolov8n.pt` to static `1x3x640x640` FP32 ONNX, applies **Dynamic INT8 quantization** (`3.33 MB`, `3.67x` smaller than FP32 ONNX) and **Static QDQ INT8 quantization** calibrated on real MAWNA frames while excluding box-decoding DFL head nodes to preserve bounding-box fidelity (`0.9988–0.9994` cosine similarity).
   - **Custom Depthwise-Separable `SafetyZoneCNN` (`safety_cnn.py`)**: Compact 4-class patch classifier (`free_corridor`, `static_obstacle`, `pedestrian_hazard`, `stop_zone`) trained on domain patches, compressed with **35% structured + L1 unstructured pruning + recovery fine-tuning**, exported to ONNX, and quantized to **INT8 QDQ** (`0.026 MB`, `100.00%` validation accuracy).

2. **Real-Time Perception, Tracking, Privacy & Dynamic A* (`mawna/vision/`, `mawna/planner/`)**
   - **IoU + Velocity Tracker & Corridor Risk Scoring (`tracker_safety.py`)**: Assigns persistent track IDs, estimates frame-to-frame motion, and flags `NOMINAL`, `CAUTION_SLOW`, `CAUTION_STOP_SIGN`, and `HAZARD_REROUTE` states.
   - **Edge Privacy Redaction**: Automatically applies Gaussian blur to upper-body person ROIs and vehicle bumper/plate regions before frame output or telemetry export.
   - **Vision-Driven Dynamic Re-Planning (`astar_planner.py`, `dstar_planner.py`, `dynamic_costmap.py`)**: Projects detected hazards onto MAWNA's grid with hard-block and radial safety-halo penalties, supporting both **Turn-Penalized Dynamic Weighted A\*** (`--planner astar`) and **Incremental State-Augmented D\* Lite** (`--planner dstar`), plus a standalone interactive Pygame D\* Lite demo in `D STAR/D_Star.py`.

3. **C++17 + CMake Edge Engine (`cpp_edge/`)**
   - Builds `mawna_core.dll` (C-ABI FFI callable from Python via `ctypes`) and `mawna_edge_bench.exe` using CMake + ONNX Runtime C++ SDK (`third_party/onnxruntime`).
   - Implements zero-dependency C++17 bilinear BGR→RGB NCHW letterboxing (`preprocess.cpp`), YOLOv8 tensor decoding + class-aware NMS (`yolo_postprocess.cpp`), `Ort::Session` inference profiling (`onnx_engine.cpp`), and C++17 Turn-Penalized Dynamic A* (`astar_core.cpp`, **`0.0313 ms`** mean planning latency on an 800-node grid).

---

### Local CPU Benchmark Results

Measured locally on CPU (`11th Gen Intel Core i5-11400H`, `onnxruntime 1.23.2`, `torch 2.14.1+cpu`):

#### YOLOv8n Object Detection (`640x640`)
| Variant | Size (MB) | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Cosine vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (Ultralytics) | 6.25 | 32.41 | 32.63 | 33.90 | 30.86 | 1.00000 |
| ONNX Runtime FP32 | 12.23 | 38.87 | 38.60 | 41.07 | 25.73 | 1.00000 |
| ONNX Runtime INT8 (Dynamic) | 3.33 | 42.65 | 42.75 | 45.39 | 23.44 | 0.99936 |
| ONNX Runtime INT8 (Static QDQ) | 3.36 | 38.95 | 38.68 | 40.62 | 25.67 | 0.99884 |
| C++17 ORT INT8 (`mawna_edge_bench`) | 3.33 | 49.12 | 47.73 | 60.73 | 20.36 | — |

#### `SafetyZoneCNN` Patch Classifier (`64x64`, 4 Safety Classes)
| Variant | Size (MB) | Val Acc (%) | Mean (ms) | P95 (ms) | FPS | Cosine vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 0.059 | 100.00% | 0.773 | 1.103 | 1293.5 | 1.00000 |
| PyTorch Pruned (35% sparsity) | 0.059 | 100.00% | 0.829 | 1.022 | 1206.1 | 0.98815 |
| ONNX Runtime FP32 | 0.047 | 100.00% | 0.059 | 0.064 | 17012.6 | 1.00000 |
| ONNX Runtime Pruned | 0.047 | 100.00% | 0.058 | 0.060 | 17208.2 | 0.98815 |
| ONNX Runtime INT8 (QDQ) | 0.026 | 100.00% | 0.074 | 0.080 | 13520.2 | 0.99984 |

---

### Planner Comparative Analysis: Regular vs. MAWNA (`--mode compare-planners`)

Compares standard unweighted **Regular A\*** and **Regular D\* Lite** against MAWNA's turn-penalized, collision-aware **MAWNA A\*** and **MAWNA D\* Lite** on `Photos/Final_Map1.png`:

| Planner | Path Cells | 90° Turns | Wall-Adj Cells | Collision Halo Cells | Expanded Nodes | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular A* | 52 | 6 | 29 | 33 | 329 | 0.91 |
| **MAWNA A\*** | 54 | **5** | **7** | **14** | **190** | **0.93** |
| Regular D* Lite | 52 | 4 | 30 | 34 | 176 | 4.06 |
| **MAWNA D\* Lite** | 54 | **3** | **7** | **13** | 503 | **5.56** |

- **Collision Avoidance**: MAWNA A\* and MAWNA D\* Lite cut wall/corner-adjacent path cells by **~76%** on `Final_Map1.png` (`29/30` $\rightarrow$ `7`) and **~90%** on the synthetic slalom grid (`41` $\rightarrow$ `4` for D\* Lite), staying centered in corridors instead of hugging walls.
- **Reduced 90° Turns**: Turn penalties lower 90° turns (`6` $\rightarrow$ `5` for A\*, `4` $\rightarrow$ `3` for D\* Lite), reducing stop-and-pivot maneuvers for differential-drive hardware.

| Scenario A: Static Map (`Final_Map1.png`) | Scenario B: Dynamic Mid-Path Replan |
| :---: | :---: |
| ![Scenario A Paths](Readme_files/Phase-3/planner_4way_paths_scenario_a.png) | ![Scenario B Dynamic Replan](Readme_files/Phase-3/planner_4way_paths_scenario_b.png) |

| Scenario C: Synthetic Slalom Grid (`18x24`) | Unified Metrics (Scenarios A, B & C) |
| :---: | :---: |
| ![Scenario C Slalom Paths](Readme_files/Phase-3/planner_4way_paths_scenario_c.png) | ![Planner Metrics Chart](Readme_files/Phase-3/planner_metrics_chart.png) |

---

### Visual Outputs

| Dynamic A\* Hazard Re-Routing | Dynamic D\* Lite Hazard Re-Routing | C++17 ORT Vision & Privacy HUD |
| :---: | :---: | :---: |
| ![Dynamic A* Re-Route](Readme_files/Phase-3/dynamic_reroute_comparison.png) | ![Dynamic D* Lite Re-Route](Readme_files/Phase-3/dynamic_reroute_dstar.png) | ![Robot Vision HUD](Readme_files/Phase-3/robot_vision_annotated.png) |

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



