import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- 1. 配置 ---
TRAJ_LEN = 80          
LANE_WIDTH = 4.0       
DIM = 128              
BATCH_SIZE = 128
N_STEPS = 4000         # 场景复杂，增加训练步数
NUM_OBSTACLES = 3      # 障碍物数量增加到 3 个

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. 复杂地图与专家生成器 ---

def get_winding_road_batch(batch_size):
    """
    生成随机的 S 型弯道作为地图基础
    返回: x坐标, Road_Center_y坐标 (即完美的车道中心线)
    """
    x = torch.linspace(0, 80, TRAJ_LEN).repeat(batch_size, 1).to(device)
    
    # 随机生成弯道的频率和幅度
    # y = A * sin(k * x)
    # A (幅度): -10米 到 10米 之间
    amplitude = (torch.rand(batch_size, 1).to(device) * 2 - 1) * 10.0
    # k (频率): 控制弯道的急缓
    frequency = 0.05 + torch.rand(batch_size, 1).to(device) * 0.05
    
    road_center_y = amplitude * torch.sin(frequency * x)
    
    # 计算切线角度 (用于后续放置障碍物和车辆朝向)
    # dy/dx = A * k * cos(k * x)
    road_angle = torch.atan(amplitude * frequency * torch.cos(frequency * x))
    
    return x, road_center_y, road_angle

def get_multi_obstacle_expert(batch_size):
    """
    生成带有多障碍物的专家轨迹
    """
    # 1. 先生成路 (作为 Anchor)
    x, road_y, angles = get_winding_road_batch(batch_size)
    
    # 2. 随机放置 3 个障碍物
    # obs_info: [Batch, 3, 2] -> (x, y)
    obs_list = []
    # 我们把障碍物放在路上的随机位置 (x=20, 40, 60 附近)
    dist_nodes = [20, 40, 60]
    
    # 记录专家的避让偏移量
    total_offset = torch.zeros_like(road_y)
    
    for i, dist in enumerate(dist_nodes):
        # 随机扰动障碍物的 x 位置
        obs_x = dist + (torch.rand(batch_size, 1).to(device) * 10 - 5)
        
        # 找到路中心在 obs_x 处的 y 值
        # 这里为了简化，我们取索引近似
        idx = (obs_x / 80.0 * TRAJ_LEN).long().clamp(0, TRAJ_LEN-1)
        # torch.gather 比较麻烦，这里用简化的索引方式（假设Batch内对齐近似）
        # 在真实工程中需要精确插值
        
        # 障碍物随机出现在：左车道、路中心、右车道
        # lateral_shift: -2, 0, +2
        lat_shift = (torch.randint(0, 3, (batch_size, 1)).to(device).float() - 1) * 2.0
        
        # 计算障碍物绝对坐标 (近似)
        # y_obs = y_road + lateral_shift
        # 这里我们简化处理，直接取 x 对应的 road_y
        row_indices = torch.arange(batch_size).to(device)
        center_y_at_obs = road_y[row_indices, idx.squeeze()]
        obs_y = center_y_at_obs.unsqueeze(1) + lat_shift
        
        obs_list.append(torch.cat([obs_x, obs_y], dim=1))
        
        # --- 专家避让逻辑 ---
        # 如果障碍物在路中间，专家往旁边绕
        # 使用高斯函数模拟避让轨迹
        # offset = sign * exp(-(x - obs_x)^2)
        
        # 简单的 heuristic: 如果障碍物在偏左，我们就往右躲，反之亦然
        avoid_direction = -1.0 * torch.sign(lat_shift + 1e-6) # 反向
        # 如果障碍物在正中间(0)，随机躲
        mask_zero = (lat_shift.abs() < 0.1).float()
        avoid_direction = avoid_direction * (1-mask_zero) + mask_zero * 1.0 
        
        # 叠加避让曲线
        d_x = x - obs_x
        # 在障碍物前后 10米 产生偏移
        avoid_curve = avoid_direction * 3.0 * torch.exp(-0.02 * d_x**2)
        total_offset += avoid_curve

    obs_tensor = torch.stack(obs_list, dim=1) # [Batch, 3, 2]
    
    # 3. 最终专家轨迹 = 路中心 + 避让偏移
    # 加上平滑噪声模拟人类
    final_y = road_y + total_offset + torch.randn_like(road_y) * 0.05
    
    traj = torch.stack([x, final_y], dim=1)
    
    # Anchor 就是路中心线 (模型输入)
    anchor = torch.stack([x, road_y], dim=1)
    
    return traj, anchor, obs_tensor

# --- 3. 支持多障碍物的模型 ---
class ComplexSceneDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 障碍物编码器: 处理 3 个障碍物
        # 输入: [Batch, 3, 2] -> Flatten -> [Batch, 6]
        self.obs_encoder = nn.Sequential(
            nn.Linear(NUM_OBSTACLES * 2, DIM),
            nn.Mish(),
            nn.Linear(DIM, DIM)
        )
        
        self.time_mlp = nn.Sequential(nn.Linear(1, DIM), nn.Mish(), nn.Linear(DIM, DIM))
        
        # 骨干网络
        self.conv_in = nn.Conv1d(2, DIM, 3, padding=1)
        
        # 更深的网络以处理复杂几何
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(DIM, DIM, 3, padding=1),
                nn.GroupNorm(8, DIM),
                nn.Mish(),
                nn.Conv1d(DIM, DIM, 3, padding=1),
                nn.GroupNorm(8, DIM),
                nn.Mish()
            ) for _ in range(4) # 4层ResNet
        ])
        self.conv_out = nn.Conv1d(DIM, 2, 3, padding=1)

    def forward(self, x, t, obstacles):
        # x: [Batch, 2, Len]
        # obstacles: [Batch, 3, 2]
        
        t_emb = self.time_mlp(t.view(-1, 1))
        
        # 展平障碍物坐标并编码
        obs_flat = obstacles.view(obstacles.shape[0], -1)
        obs_emb = self.obs_encoder(obs_flat)
        
        # 全局条件
        global_cond = (t_emb + obs_emb).unsqueeze(-1)
        
        h = self.conv_in(x)
        for layer in self.layers:
            h = h + layer(h) + global_cond
            
        return self.conv_out(h)

# --- 4. 训练 ---
model = ComplexSceneDiffusion().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print(f"开始训练复杂场景 (S弯道 + {NUM_OBSTACLES}障碍物)...")

for step in range(N_STEPS):
    # 生成数据
    gt_traj, anchor, obstacles = get_multi_obstacle_expert(BATCH_SIZE)
    
    # 扩散过程
    t = torch.rand(BATCH_SIZE).to(device)
    noise = torch.randn_like(gt_traj)
    # 对 Anchor 加噪作为输入 (Truncated trick)
    # 注意：这里我们其实是用 GT 加噪训练，但在推理时会用 Anchor 加噪
    x_t = (1 - t.view(-1, 1, 1)) * gt_traj + t.view(-1, 1, 1) * noise
    
    pred_x0 = model(x_t, t, obstacles)
    
    # Loss: MSE + 平滑度约束
    loss = nn.MSELoss()(pred_x0, gt_traj)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if step % 1000 == 0:
        print(f"Step {step}, Loss: {loss.item():.5f}")

# --- 5. 可视化生成 ---
def plot_complex_scenario(ax, road_x, road_y, obs, traj, title):
    # 1. 绘制道路 (S型)
    # 计算路的两边边界 (简化计算：直接上下平移)
    # 严谨做法是沿法向量平移，但在小曲率下直接平移y轴视觉误差不大
    left_bound = road_y + LANE_WIDTH/2
    right_bound = road_y - LANE_WIDTH/2
    
    # 填充路面颜色
    ax.fill_between(road_x, left_bound, right_bound, color='#404040', alpha=0.8, label='Road')
    ax.plot(road_x, road_y, 'w--', linewidth=1, alpha=0.5, label='Centerline (Anchor)')
    ax.plot(road_x, left_bound, 'y-', linewidth=2)
    ax.plot(road_x, right_bound, 'y-', linewidth=2)
    
    # 2. 绘制障碍物
    for ob in obs:
        # 用红色圆圈表示障碍物
        circle = patches.Circle((ob[0], ob[1]), radius=1.0, color='#ff3333', ec='black')
        ax.add_patch(circle)
    
    # 3. 绘制生成轨迹
    ax.plot(traj[0], traj[1], color='#00ffcc', linewidth=3, label='Diffusion Plan')
    ax.scatter(traj[0][::4], traj[1][::4], color='#00ffcc', s=15)
    
    # 绘制车
    final_x, final_y = traj[0][-1], traj[1][-1]
    rect = patches.Rectangle((final_x-2, final_y-1), 4, 2, color='#00ffcc', alpha=0.5)
    ax.add_patch(rect)

    ax.set_title(title)
    ax.set_aspect('equal') # 关键：保持XY比例一致，才能看出弯道形状
    ax.set_xlim(0, 80)
    ax.set_ylim(-15, 15)

# --- 6. 运行测试 (修正版) ---
print("\n生成测试场景...")
model.eval()

# 创建 3 个不同的测试场景
fig, axes = plt.subplots(3, 1, figsize=(10, 12))

with torch.no_grad():
    # 1. 获取数据
    # get_multi_obstacle_expert 返回的 anchors 形状已经是 [Batch, 2, Len]
    _, anchors, obstacles = get_multi_obstacle_expert(3)
    
    # 2. 准备输入
    # Truncated 初始噪声
    fake_t = torch.tensor([0.4]).repeat(3).to(device)
    
    # 输入 = Anchor + 少量噪声
    # 注意：anchors 是 [3, 2, 80]，这里直接加噪，不要 permute
    noisy_anchor = anchors + torch.randn_like(anchors) * 0.2
    
    # 3. 推理 (修正点：这里直接传入，删掉了 .permute)
    generated_trajs = model(noisy_anchor, fake_t, obstacles)
    
    # 数据已经都在 GPU 上且形状为 [B, 2, L]，准备绘图
    # 不需要 permute，保持 [B, 2, L] 方便切片

    for i in range(3):
        ax = axes[i]
        
        # 提取当前 Batch 的数据 (.cpu().numpy())
        # anchors[i] shape is [2, 80]
        # anchors[i, 0] 是 X 坐标数组, anchors[i, 1] 是 Y 坐标数组
        cur_road_x = anchors[i, 0].cpu().numpy()
        cur_road_y = anchors[i, 1].cpu().numpy()
        
        cur_obs = obstacles[i].cpu().numpy() # [3, 2]
        cur_traj = generated_trajs[i].cpu().numpy() # [2, 80]
        
        plot_complex_scenario(ax, cur_road_x, cur_road_y, cur_obs, cur_traj, f"Scenario {i+1}: Curvy Road & 3 Obstacles")

plt.tight_layout()
plt.show()