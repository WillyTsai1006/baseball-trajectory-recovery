# ⚾ Baseball Trajectory Restoration Project

## 1. Executive Summary
This project addresses the challenge of restoring a precise 2D baseball trajectory from high-noise measurements affected by **Rolling Shutter distortion** and **sparse outliers (2%)**.

By implementing a **Hybrid Iterative Kalman Smoother** with **Global Constrained Initialization**, this solution successfully decouples the non-linear dependency between position and timestamp.

**Final Verification Results:**
* **Accuracy (RMSE):** **1.7379 pixels** (Target: < 3.00 pixels) — **PASS ✅**
* **Latency:** **~0.27 ms/frame** (Target: < 50.0 ms) — **PASS ✅**

---

## 2. The AI Audit Report
*(Mandatory section describing the flaw in the initial AI suggestion and the candidate's fix)*

### **🔴 Incident Description**
The AI assistant initially proposed a **Standard Kalman Filter** to track the baseball. While theoretically sound for linear tracking, the solution failed significantly (RMSE ~7.8 px) on this specific dataset due to the **Rolling Shutter effect** and initialization sensitivity.

### **⚠️ Root Cause Analysis**
1.  **Causality Violation:** The Rolling Shutter effect introduces a dependency where $t_{meas} = f(y_{true})$. A standard sequential filter tries to estimate $y_{t}$ based on $t_{meas}$, but $t_{meas}$ itself depends on the unknown $y_{true}$. This circular dependency caused a permanent phase lag.
2.  **Initialization Bias:** The AI suggested using the first two frames for initialization. Since the dataset contains 2% outliers (large spikes), if the first few frames were corrupted, the filter initialized with an incorrect velocity vector, leading to divergence.

### **🟢 The Candidate's Fix: Iterative Global Solver**
I re-engineered the solution from a simple tracker to a **Hybrid Iterative Solver**:
1.  **Global Constrained Initialization:** Instead of trusting the first two points, I implemented a robust `polyfit` over **all valid data points** to determine the initial state $[x_0, y_0, v_{x0}, v_{y0}]$. This forces the filter to start on the correct global trajectory.
2.  **Iterative Time Correction:** I wrapped the Kalman Smoother in an outer loop (5 iterations). In each pass, the smoothed trajectory from the previous iteration is used to **recalculate the precise Rolling Shutter delay** for every frame. This decouples the time-position dependency.
3.  **Pre-processing Outlier Rejection:** Implemented a rolling median filter to identify and mask outliers as `NaN` before they enter the Kalman Filter.

---

## 3. Technical Implementation

### **Core Algorithm: Iterative Kalman Restorer**
Source code: `src/kalman_filter.py`

#### **Step 1: Outlier Detection (Pre-processing)**
A rolling window (size=7) median filter is used to detect anomalies. Data points deviating from the local median by more than 25 pixels are masked as `NaN`. The Kalman Filter treats these as missing observations and relies purely on the prediction step (physics model).

#### **Step 2: Global Initialization**
To prevent "Garbage In, Garbage Out," the initial state is derived from the entire dataset:
* **X-axis:** Linear regression ($x = vt + x_0$).
* **Y-axis:** Physics-constrained regression. We subtract the known gravity term ($y_{linear} = y - 0.5gt^2$) and perform linear regression on the residuals.

#### **Step 3: Iterative Smoothing Loop**
The algorithm performs 5 iterations to converge on the true trajectory:
1.  **Kalman Forward Pass:** Predicts trajectory with high confidence in the physics model ($Q \approx 10^{-8}$).
2.  **RTS Backward Pass:** Smooths the trajectory and eliminates lag.
3.  **Time Update:** Uses the smoothed Y-position to recalculate the specific timestamp for each frame:
    $$t_{actual} = t_{frame} + \frac{y_{smooth}}{H_{sensor}} \times T_{readout}$$

---

## 4. Performance Verification

Run `main.py` to reproduce the following metrics. The test environment is a standard single-core CPU runtime.

| Metric | Target | **Achieved** | Status |
| :--- | :--- | :--- | :--- |
| **Accuracy (Total RMSE)** | < 3.00 pixels | **1.7379 pixels** | **PASS ✅** |
| **Latency (Per Frame)** | < 50.0 ms | **0.27 ms** | **PASS ✅** |

---

## 5. File Structure

```text
baseball_project/
├── data/
│   ├── noisy_measurement.csv  # Raw noisy input
│   └── ground_truth.csv       # Ground truth for validation
├── src/
│   ├── __init__.py
│   ├── data_gen.py            # Data generation script (Reproducible environment)
│   └── kalman_filter.py       # [Core] IterativeKalmanRestorer Class
├── main.py                    # [Entry] Loads data, runs solver, prints metrics
├── analysis.ipynb             # [Analysis] Visualization & detailed derivation
└── README.md                  # Project Documentation
```

## 6. Usage
1. Install Dependencies:

```Bash
pip install numpy pandas matplotlib scikit-learn
```
2. Generate Data (Optional): If the CSV files are missing, regenerate them using:

```Bash
python src/data_gen.py
```
3. Run Verification:

```Bash
python main.py
```
4. View Analysis: Open analysis.ipynb to see the trajectory visualization (Comparison of Noisy Input vs. Restored Trajectory).