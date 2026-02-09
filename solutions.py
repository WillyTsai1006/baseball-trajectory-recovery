import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# 1. 定義 Kalman Filter 
class PhysicsKalmanFilter:
    def __init__(self, dt_initial, initial_state):
        self.state = np.array(initial_state) 
        self.P = np.eye(4) * 0.5 
        self.R = np.eye(2) * 100
        self.Q = np.eye(4) * 0.05
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.g = 9.8 * 100 

    def predict(self, dt):
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        self.state = F @ self.state
        self.state[1] += 0.5 * self.g * dt**2 
        self.state[3] += self.g * dt
        self.P = F @ self.P @ F.T + self.Q

    def update(self, measurement):
        z = np.array(measurement)
        y_residual = z - (self.H @ self.state)
        # Adaptive R : 門控
        # 如果誤差 > 20 (明顯雜訊)，R 直接乘 1000 倍 (幾乎不更新)
        error_dist = np.linalg.norm(y_residual)
        adaptive_factor = 1.0
        if error_dist > 20: 
            adaptive_factor = 1000.0
        current_R = self.R * adaptive_factor
        S = self.H @ self.P @ self.H.T + current_R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y_residual
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P

    def get_position(self):
        return self.state[0], self.state[1]

# 2. 主程式
df_meas = pd.read_csv('noisy_measurement.csv')
ground_truth = pd.read_csv('ground_truth.csv')
# 算出第 0 幀的「物理時間」 (包含 Rolling Shutter 延遲)
# 先用量測到的 y 來估算延遲
H_SENSOR = 1080
READOUT_TIME = 0.015
delay_0 = (df_meas.iloc[0]['y_meas'] / H_SENSOR) * READOUT_TIME
prev_time = df_meas.iloc[0]['timestamp'] + delay_0 # 這是真正的 t0
# 初始化狀態
num_init = 5
dt_init = (df_meas.iloc[num_init]['timestamp'] + (df_meas.iloc[num_init]['y_meas']/H_SENSOR)*READOUT_TIME) - prev_time
vx = (df_meas.iloc[num_init]['x_meas'] - df_meas.iloc[0]['x_meas']) / dt_init
vy = (df_meas.iloc[num_init]['y_meas'] - df_meas.iloc[0]['y_meas']) / dt_init
initial_state = [df_meas.iloc[0]['x_meas'], df_meas.iloc[0]['y_meas'], vx, vy]
kf = PhysicsKalmanFilter(dt_initial=0.016, initial_state=initial_state)
restored_path = []
# 補上第 0 幀的結果
restored_path.append({'t': df_meas.iloc[0]['timestamp'], 'x_est': initial_state[0], 'y_est': initial_state[1]})
for index, row in df_meas.iloc[1:].iterrows():
    # 預測型 RS 修正
    dt_nominal = 0.016
    pred_y_guess = kf.state[1] + kf.state[3] * dt_nominal + 0.5 * kf.g * dt_nominal**2
    delay = (pred_y_guess / H_SENSOR) * READOUT_TIME 
    current_time = row['timestamp'] + delay
    dt = current_time - prev_time
    # Predict
    kf.predict(dt)
    # Gate & Update
    pred_x, pred_y = kf.get_position()
    dist = np.sqrt((row['x_meas'] - pred_x)**2 + (row['y_meas'] - pred_y)**2)
    kf.update([row['x_meas'], row['y_meas']])
    if dist > 50:
        print(f"Frame {index}: Huge Outlier! R scaled up.")
    final_x, final_y = kf.get_position()
    restored_path.append({'t': row['timestamp'], 'x_est': final_x, 'y_est': final_y})
    prev_time = current_time
df_restored = pd.DataFrame(restored_path)
# 3. 驗收
rmse_x = np.sqrt(mean_squared_error(ground_truth['x_true'], df_restored['x_est']))
rmse_y = np.sqrt(mean_squared_error(ground_truth['y_true'], df_restored['y_est']))
total_rmse = np.sqrt(rmse_x**2 + rmse_y**2)
print(f"------------------------------------------------")
print(f"🎯 Final Fix Result!")
print(f"Total RMSE (Error): {total_rmse:.2f} pixels")
print(f"------------------------------------------------")
plt.figure(figsize=(12, 7))
plt.plot(ground_truth['x_true'], ground_truth['y_true'], 'g-', linewidth=2, label='Ground Truth')
plt.scatter(df_meas['x_meas'], df_meas['y_meas'], c='r', s=10, alpha=0.5, label='Noisy Input')
plt.plot(df_restored['x_est'], df_restored['y_est'], 'b--', linewidth=2, label='Optimized Output')
plt.gca().invert_yaxis()
plt.legend()
plt.grid(True)
plt.show()