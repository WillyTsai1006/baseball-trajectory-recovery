import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. 設定上帝參數 (God Parameters)
FPS = 60                # 相機幀率
READOUT_TIME = 0.015    # Rolling Shutter 讀取時間 (15ms)
H_SENSOR = 1080         # 相機高度 (像素)
NOISE_STD = 5           # 雜訊標準差 (像素)
OUTLIER_PROB = 0.02     # 出現離群值的機率 (2%)
# 物理初始狀態 (由左往右投出的球)
t_total = 1.0           # 飛行時間 (秒)
steps = int(FPS * t_total)
t_frames = np.linspace(0, t_total, steps)
# 物理模型：含重力的拋物線 (簡化版，無阻力)
# x = v0 * t
# y = y0 + vy * t + 0.5 * g * t^2
g = 9.8                 # 重力加速度 (m/s^2)
scale = 100             # 像素/米 的比例尺 (假設 1m = 100 pixel)
# 初始速度與位置
x0, y0 = 100, 200
vx, vy = 800, 300       # 像素速度
# 2. 產生 Ground Truth (完美的物理軌跡)
true_x = x0 + vx * t_frames
true_y = y0 + vy * t_frames + 0.5 * (g * scale) * t_frames**2
true_z = np.zeros_like(true_x) # 假設 2D 平面，Z=0
ground_truth = pd.DataFrame({
    't': t_frames,
    'x_true': true_x,
    'y_true': true_y
})
# 3. 模擬 Rolling Shutter & Noise
measured_data = []
for i, t_start in enumerate(t_frames):
    # Rolling Shutter 效應
    # 相機掃描到球的那一瞬間，球其實已經移動了
    # 掃描時間 t_scan 取決於球在畫面上的 Y 位置 (由上往下掃)
    # 這是一個近似解，簡單模擬時間延遲
    # 先猜一個大概的 Y 位置來算延遲
    y_approx = true_y[i]
    # 掃描延遲：球越下面 (y 越大)，讀取時間越晚
    scan_delay = (y_approx / H_SENSOR) * READOUT_TIME
    # 真正的物理時間 = 幀開始時間 + 掃描延遲
    t_actual = t_start + scan_delay
    # 在這個 t_actual 的真實位置
    x_distorted = x0 + vx * t_actual
    y_distorted = y0 + vy * t_actual + 0.5 * (g * scale) * t_actual**2
    # 加入雜訊 (Gaussian Noise) 
    noise_x = np.random.normal(0, NOISE_STD)
    noise_y = np.random.normal(0, NOISE_STD)
    # 加入 Outlier (模擬燈光閃爍)
    if np.random.rand() < OUTLIER_PROB:
        # 隨機產生一個離譜的數值
        noise_x += np.random.choice([-100, 100])
        noise_y += np.random.choice([-100, 100])
    measured_data.append({
        'frame_id': i,
        'timestamp': t_start,  # 這是相機以為的時間
        'x_meas': x_distorted + noise_x,
        'y_meas': y_distorted + noise_y
    })
df_meas = pd.DataFrame(measured_data)
# 4. 存檔與視覺化
df_meas.to_csv('noisy_measurement.csv', index=False)
ground_truth.to_csv('ground_truth.csv', index=False)
print("✅ Data Generated!")
print("1. ground_truth.csv (答案)")
print("2. noisy_measurement.csv (題目)")
# 畫圖檢查一下
plt.figure(figsize=(10, 6))
plt.plot(ground_truth['x_true'], ground_truth['y_true'], 'g-', label='Ground Truth (Perfect)')
plt.scatter(df_meas['x_meas'], df_meas['y_meas'], c='r', s=10, label='Measured (Rolling Shutter + Noise)')
plt.gca().invert_yaxis() # 影像座標 Y 向下
plt.title('The Challenge Data: Can you restore the Green line from the Red dots?')
plt.legend()
plt.grid(True)
plt.show()