import time
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from src.kalman_filter import IterativeKalmanRestorer

def main():
    # 1. 讀取資料
    try:
        df_meas = pd.read_csv('data/noisy_measurement.csv')
        ground_truth = pd.read_csv('data/ground_truth.csv')
        print(f"✅ Data loaded. Frames: {len(df_meas)}")
    except FileNotFoundError:
        print("❌ Error: 'noisy_measurement.csv' not found.")
        return
    # 2. 執行並計時 (Latency Test)
    print("Running Iterative Kalman Restorer...")
    start_time = time.time()
    solver = IterativeKalmanRestorer()
    solver.fit_and_predict(df_meas)
    end_time = time.time()
    total_time = end_time - start_time
    per_frame_ms = (total_time / len(df_meas)) * 1000
    # 3. 準確度驗證 (Accuracy Test)
    pred_x, pred_y = solver.get_ground_truth_prediction()
    # 截斷並對齊數據
    n = min(len(ground_truth), len(pred_x))
    gt_x = ground_truth['x_true'].values[:n]
    gt_y = ground_truth['y_true'].values[:n]
    rmse_x = np.sqrt(mean_squared_error(gt_x, pred_x[:n]))
    rmse_y = np.sqrt(mean_squared_error(gt_y, pred_y[:n]))
    total_rmse = np.sqrt(rmse_x**2 + rmse_y**2)
    # 4. 輸出報告
    print("-" * 40)
    print("FINAL REPORT")
    print("-" * 40)
    print(f"[Accuracy Check]")
    print(f"RMSE:    {total_rmse:.4f} pixels (Target: < 3.0)")
    print(f"Status:  {'PASS ✅' if total_rmse < 3.0 else 'FAIL ❌'}")
    print(f"\n[Latency Check]")
    print(f"Total Time: {total_time:.4f} sec")
    print(f"Per Frame:  {per_frame_ms:.2f} ms (Target: < 50ms)")
    print(f"Status:     {'PASS ✅' if per_frame_ms < 50 else 'FAIL ❌'}")
    print("-" * 40)

if __name__ == "__main__":
    main()