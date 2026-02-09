import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

class IterativeKalmanRestorer:
    def __init__(self, h_sensor=1080, readout_time=0.015):
        self.H_SENSOR = h_sensor
        self.READOUT_TIME = readout_time
        self.g = 9.8 * 100  # 980 pixel/s^2

    def detect_outliers(self, data, threshold=25):
        """
        使用滾動中位數偵測離群值
        """
        median = pd.Series(data).rolling(window=7, center=True, min_periods=1).median().values
        residuals = np.abs(data - median)
        return residuals > threshold

    def run_kalman_pass(self, df, timestamps, outlier_mask):
        # 1. 初始化 (Initialization)
        valid_idx = np.where(~outlier_mask)[0]
        if len(valid_idx) < 5: return None
        t_sample = timestamps[valid_idx]
        x_sample = df['x_meas'].values[valid_idx]
        y_sample = df['y_meas'].values[valid_idx]
        # 全域擬合初始化 (Global Polyfit Init)
        # 利用所有有效點擬合出一條物理軌跡，並計算在 t=timestamps[0] 的狀態
        # 這確保了即使前幾幀是 Outliers，起始狀態依然精準
        # X 軸：線性 (x = vt + x0)
        p_x = np.polyfit(t_sample, x_sample, 1)
        x_start = np.polyval(p_x, timestamps[0]) # 強制對齊到第 0 幀時間
        vx_start = p_x[0]
        # Y 軸：拋物線 (y = 0.5gt^2 + vt + y0)
        # 先扣除重力項，轉為線性擬合
        y_linear = y_sample - 0.5 * self.g * t_sample**2
        p_y = np.polyfit(t_sample, y_linear, 1)
        # y(t) = 0.5gt^2 + vt + y0
        y_start = np.polyval(p_y, timestamps[0]) + 0.5 * self.g * timestamps[0]**2
        vy_start = p_y[0] + self.g * timestamps[0]
        state = np.array([x_start, y_start, vx_start, vy_start])
        # KF 參數
        P = np.eye(4) * 1.0
        Q = np.eye(4) * 1e-8 # 極小 Q，強迫平滑
        R = np.eye(2) * 25.0
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        history = []
        # 2. Forward Pass
        for k in range(len(df)):
            if k == 0:
                dt = 0
            else:
                dt = timestamps[k] - timestamps[k-1]
            # Predict
            F = np.array([
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
            x_prior = F @ state
            x_prior[1] += 0.5 * self.g * dt**2
            x_prior[3] += self.g * dt
            P_prior = F @ P @ F.T + Q
            # Update (僅在非 Outlier 時更新)
            if not outlier_mask[k]:
                z = np.array([df['x_meas'].values[k], df['y_meas'].values[k]])
                y_res = z - (H @ x_prior)
                S = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(S)
                
                state = x_prior + K @ y_res
                P = (np.eye(4) - K @ H) @ P_prior
            else:
                state = x_prior
                P = P_prior
            history.append({
                'x_prior': x_prior, 'P_prior': P_prior,
                'x_post': state.copy(), 'P_post': P.copy(), 'F': F
            })
        # 3. Backward Pass (RTS Smoother)
        n = len(history)
        smoothed = [None] * n
        smoothed[-1] = history[-1]['x_post']
        for k in range(n - 2, -1, -1):
            x_post = history[k]['x_post']
            P_post = history[k]['P_post']
            x_prior_next = history[k+1]['x_prior']
            P_prior_next = history[k+1]['P_prior']
            F_next = history[k+1]['F']
            # 使用 pseudo-inverse 增加數值穩定性
            C = P_post @ F_next.T @ np.linalg.pinv(P_prior_next)
            smoothed[k] = x_post + C @ (smoothed[k+1] - x_prior_next)  
        return smoothed

    def fit_and_predict(self, df_meas):
        # 1. 預處理：標記 Outliers
        x_out = self.detect_outliers(df_meas['x_meas'].values)
        y_out = self.detect_outliers(df_meas['y_meas'].values)
        outlier_mask = x_out | y_out
        # 2. 迭代優化 (Iterative Refinement)
        # 初始時間猜測
        t_current = df_meas['timestamp'].values + \
                   (df_meas['y_meas'].values / self.H_SENSOR) * self.READOUT_TIME
        best_smoothed = None
        # 執行 5 次迭代以確保收斂
        for i in range(5):
            smoothed = self.run_kalman_pass(df_meas, t_current, outlier_mask)
            if smoothed is None:
                raise ValueError("Initialization failed: Not enough valid points.")           
            best_smoothed = smoothed           
            # 更新時間戳記
            y_smooth_values = np.array([s[1] for s in smoothed])
            t_new = df_meas['timestamp'].values + \
                   (y_smooth_values / self.H_SENSOR) * self.READOUT_TIME
            t_current = t_new
        self.final_states = best_smoothed
        return self

    def get_ground_truth_prediction(self, original_timestamps=None):
        # 將結果從 "物理時間" 映射回 "幀時間"
        recon_x = []
        recon_y = []
        for k, s in enumerate(self.final_states):
            # s 是在 t_current[k] (物理時間) 的狀態
            # 我們要推回 t_frame (原始 timestamp)
            # t_frame = t_current - delay
            # 所以 dt_back = -delay
            y_curr = s[1]
            delay = (y_curr / self.H_SENSOR) * self.READOUT_TIME
            dt_back = -delay
            
            x_frame = s[0] + s[2] * dt_back
            y_frame = s[1] + s[3] * dt_back + 0.5 * self.g * (dt_back**2)
            recon_x.append(x_frame)
            recon_y.append(y_frame)
        return recon_x, recon_y