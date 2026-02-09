# High-Speed Baseball Trajectory Recovery ⚾️

## Project Overview
This project implements a **Physics-Informed Kalman Filter** to track high-velocity baseballs (100mph+) from standard CMOS camera footage. The system is designed to robustly handle two major challenges:
1.  **Rolling Shutter Distortion:** Correcting the geometric warping caused by row-by-row sensor readout (15ms latency).
2.  **Sensor Noise & Outliers:** Filtering out Gaussian noise and rejecting large anomalies caused by stadium lighting flickers.

## Key Performance
* **Final RMSE:** **4.14 pixels** (approx. 0.38% error relative to 1080p frame height).
* **Robustness:** Successfully identified and rejected large outliers (e.g., Frame 19, 32) using an Adaptive R mechanism.

## Technical Architecture

### 1. Physics-Informed State Estimation
Unlike standard trackers that assume constant velocity, this implementation injects **Gravity ($g=9.8$)** directly into the state transition model.
* **State Vector:** $[x, y, v_x, v_y]^T$
* **Process Noise ($Q$):** Tuned to $0.05$ to balance trajectory smoothness with responsiveness.

### 2. Predictive Rolling Shutter Correction
The system decouples the "Measurement Time" from the "Physical Time".
$$t_{physical} = t_{timestamp} + \frac{y_{predicted}}{H_{sensor}} \times T_{readout}$$
* **Optimization:** Instead of using noisy measurements to calculate delay, the system uses the **Predicted State** from the previous frame, eliminating jitter in the time domain.

### 3. Adaptive Gating Mechanism (Adaptive R)
To handle outliers without hard-thresholding artifacts:
* If the measurement residual (innovation) exceeds 20 pixels, the Measurement Noise Covariance ($R$) is scaled up by **1000x**.
* This effectively switches the filter into a temporary **"Coast Mode"**, relying on the physics model until valid data returns.

## How to Run
1. Install dependencies:
```bash
pip install numpy pandas matplotlib scikit-learn
```
2. Generate synthetic data (Optional):
```bash
python data_generator.py
```
3. Run the restoration pipeline:
```Bash
python solutions.py
```

## Author
Willy Tsai