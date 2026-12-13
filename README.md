# Classical Computer Vision on Edge CPU — Conveyor Analytics & One-Shot Counting

Two lightweight, deterministic computer vision systems built to run in real time on a standard laptop CPU without training deep neural networks:

1. **Task 1 (`Task_1/`):** Real-Time Conveyor Belt Object Counter, Per-Object Speed & Independent Belt Speed Monitor
2. **Task 2 (`Task_2/`):** Training-Free One-Shot Object Counting & Classification from a Single Reference Crop per Class

---

## Task 1 — Real-Time Conveyor Belt Counter & Speed Monitor

### 1. Problem Understanding
The goal was to extract three decoupled physical metrics from a single low-angle `640×480` camera stream on a laptop CPU:
* **Cumulative Object Count (`Passed`):** Count every item crossing a virtual line once—without double-counting when the belt slows down, jitters, or pauses mid-crossing.
* **Individual Object Speed (`cm/s`):** Measure the live physical speed of each tracked item independently.
* **Independent Belt Speed (`cm/s`):** Measure the belt's own velocity separately from the items riding on it—reporting live speed on an empty moving belt and `0.0 cm/s` when stopped even with items visible.

To replicate a tilted CCTV camera without a factory conveyor, I stacked single-colored purple paper sheets over a dark mat, punched small pinholes along the right edge as surface markers, and pulled the top sheet manually under an acute-angle webcam. This setup reproduces perspective foreshortening, uneven manual feed spacing, stops directly on the counting line, touching objects, and mid-run lighting changes.

### 2. How It Clicked & Solution Approach
Looking at the oblique camera angle, raw pixel displacement is distorted by perspective and produces zero signal when the belt is empty. Instead of reaching for a heavy neural network, I broke the problem into two measurement tracks running alongside each other on every frame, anchored to physical geometry:

1. **Planar Homography Calibration (`calibrate_belt.py` → `config/setup.json`):**  
   Maps four measured physical corners of the belt lane (in `cm`) via a $3\times 3$ homography matrix. Projecting every object's bottom-center contact pixel and every belt marker into belt-plane centimeters ensures all distances and speeds are true physical measurements.
2. **Decoupled Belt Speed via Edge Pinholes:**  
   Along the user-selected right-edge lane (`M` key), `find_pinholes()` tracks dark circular markers (`3–140 px`) surrounded by at least `60%` matching belt pixels. This measures belt displacement (`belt_step_cm`) and velocity independently of foreground objects.
3. **Illumination-Resistant CIE `Lab` Segmentation:**  
   Computes weighted `Lab` color distance (`[0.45, 1.0, 1.0]`, threshold `19`) against clicked belt patches. Down-weighting luminance ($L^*$) suppresses cast shadows, while `--adaptive-light` (`estimate_light_shift`) tracks chroma-matched belt pixels and subtracts their median $L^*$ drift in real time.
4. **Crease-Guided Touching Object Separation:**  
   Applies an $L^*$-channel morphological black-hat filter (`15×15` ellipse, weight `0.65`) to carve dark contact seams out of the L2 distance transform, then extracts local maxima (`35×35` window, `MIN_SEED_RADIUS = 8.0 px`) to split touching items of different sizes without splitting single elongated bottles. Border-touching clusters (`border_hits <= 45 px`) are split before area filtering so multi-item groups entering at the lane edge are tracked early.
5. **Belt-Predicted Tracking, Hysteresis Counting & Wall-Clock OLS:**  
   Shifts object search gates forward by measured `belt_step_cm`, registers a count only after a track spans both sides of a `±0.5 cm` hysteresis band around the yellow line (with a lateral duplicate guard), and computes velocities via a `0.40 s` rolling ordinary least-squares (OLS) regression over `time.perf_counter()` timestamps—clamping stationary jitter (`< 0.6 cm/s`) to `0.0 cm/s`.

### 3. Quick Start (Task 1)
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Calibrate the 4 belt corners (in cm) and counting line once
python Task_1/calibrate_belt.py

# 3. Run live tracking, per-object speed, belt speed, adaptive lighting & touching-object split
python Task_1/counter.py --track --speeds --adaptive-light --split-touching
```
**Runtime controls:** `C` reset count · `R` resample belt color · `M` reselect pinhole lane · `Space` play/pause (video mode) · `Q` quit

### 4. Bench Results & Known Boundaries (Task 1)
| Condition | Ground Truth / Reference | System Output (`counter.py`) | Notes |
| :--- | :--- | :--- | :--- |
| **Object Crossing Count** | `[X]` items (hand count) | `Passed: [X]` | Single count per item across spaced & touching runs |
| **Belt Speed Accuracy** | `[Y]` cm/s (ruler & stopwatch) | `[Y]` cm/s | Reads `0.0 cm/s` when stopped with items on belt |
| **Pause & Resume on Line** | Full stop directly on yellow line | `0.0 cm/s` stopped; `+1` on resume | `±0.5 cm` hysteresis band prevents repeat triggers |
| **Throughput (`640×480`)** | Laptop CPU (no GPU) | `~[N] FPS` | Deterministic OpenCV pipeline |

* **Current limits:** Items matching the exact belt color blend into the `Lab` mask, boxes packed flush with zero shadow crease merge into a single blob, and punched pinholes are a bench stand-in for physical belt texture.
* **Proposed industrial scaling (not implemented):** On a real factory conveyor, replace pinholes with masked Lucas-Kanade optical flow on natural belt texture (or a quadrature shaft encoder), use a global-shutter camera with diffused LED lighting, and keep the fast CPU `Lab` mask as a front gate—passing only merged clusters to a lightweight quantized detector so edge hardware stays fast.

*(See [`Task_1/APPROACH.md`](Task_1/APPROACH.md) for detailed design trade-offs, failure logs, and deployment notes.)*

---

## Task 2 — Training-Free One-Shot Object Counting & Classification

### 1. Problem Understanding
The goal was to detect, separate, count, and classify multiple object classes on edge/CPU hardware using **only a single reference crop per class**—with zero model training or fine-tuning—while staying robust to natural surface variations and cast shadows.

### 2. How It Clicked & Solution Approach
This problem clicked from a 4th-semester nucleus-counting coursework pipeline (`foreground mask → distance transform → local peak seeds → watershed segmentation`). I adapted that same deterministic geometry and paired it with per-region color and texture matching against each class's single reference crop:

1. **Shadow-Free Chroma Segmentation (`Lab` `a*, b*`):**  
   Segmenting foreground objects using the chrominance channels `(a*, b*)` of CIE `Lab` space isolates items cleanly from the background without letting cast shadows around object bases distort their boundaries.
2. **Distance-Transform & Watershed Separation:**  
   Computes the Euclidean distance transform on the binary foreground mask, extracts local maxima as object seeds, and runs watershed segmentation to partition touching or closely spaced items into individual object masks.
3. **Blemish-Resistant Color & Texture Matching:**  
   For each segmented region, color statistics and local texture descriptors are compared against the single reference crop per class. Using the **25th percentile of the `a*` channel** (rather than the mean) prevents localized natural blemishes—such as brown spots on a lime—from skewing its red-green color signature and misclassifying it as a tomato.

### 3. Bench Results & Known Boundaries (Task 2)
* **Measured Performance:** Achieved **10/10** counting and classification accuracy in **~50 ms per image** on laptop CPU across test scenes with slight spacing between items.
* **Known Boundary:** Tightly packed objects pressed together with overlapping distance-transform peaks merge into a single watershed region—a well-defined physical limit for training-free classical segmentation before introducing a lightweight learned detector.

---

## Repository Structure
```text
Guardex_AI_internship_Task/
├── config/
│   └── setup.json             # Saved homography matrix, belt corners (cm) & counting line
├── Task_1/
│   ├── calibrate_belt.py      # Interactive 4-point belt calibration & line setup
│   ├── counter.py             # Real-time counting, item speed & belt speed monitor
├── Task_2/
│   └── ...                    # One-shot watershed counter & color/texture classifier
├── requirements.txt           # Python dependencies (opencv-python, numpy)
└── README.md
```