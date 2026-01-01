import torch
import numpy as np
import matplotlib.pyplot as plt
from nuscenes.map_expansion.map_api import NuScenesMap

# --- 1. 配置路径 (修改为你自己的路径) ---
dataroot = r"/home/one/src/diffusiondrive/nuscenes-mini" 
map_name = 'singapore-onenorth'

# --- 2. 准备真实地图数据 ---
print("正在加载 NuScenes 地图...")
nusc_map = NuScenesMap(dataroot=dataroot, map_name=map_name)

# 我们选一个比较有代表性的位置（这里有弯道）
# 你可以在之前的图中找自己喜欢的坐标
my_x, my_y = 390, 1100 

# 查找最近的车道
nearest_lane_token = nusc_map.get_closest_lane(my_x, my_y, radius=50)
if not nearest_lane_token:
    raise ValueError("选的点附近没路，换个坐标试试！")

# 提取车道中心线 (Anchor)
print(f"提取车道 Anchor: {nearest_lane_token}")
pose_data = nusc_map.discretize_lanes([nearest_lane_token], resolution_meters=0.5)
lane_poses = pose_data[nearest_lane_token]
# 拿到 (x, y) 数组
lane_coords = np.array([p[:2] for p in lane_poses])

# 截取一段作为我们的规划区间 (比如取前 40 米)
# 真实车道可能很长，我们只取一段
traj_len = min(80, len(lane_coords))
anchor_np = lane_coords[:traj_len] 

# 转成 Tensor
anchor = torch.tensor(anchor_np, dtype=torch.float32, requires_grad=False)
# 初始化我们要优化的轨迹 (从 Anchor 开始)
plan_traj = anchor.clone()
plan_traj.requires_grad = True # 开启梯度，允许修改

# --- 3. 设置障碍物 ---
# 我们把障碍物放在 Anchor 的第 20 个点的位置 (路中间挡路)
obs_idx = int(traj_len * 0.6) # 放在 60% 处
obs_pos = anchor[obs_idx].detach().clone() 
# 稍微偏移一点点，别完全重合
obs_pos[0] += 0.5 

# --- 4. 核心：定义损失函数 (Guidance) ---
optimizer = torch.optim.Adam([plan_traj], lr=0.1)

print("开始规划 (Optimization)...")
for i in range(150):
    optimizer.zero_grad()
    
    # Loss 1: 碰撞惩罚 (离障碍物越远越好)
    # 计算轨迹所有点到障碍物的距离
    dists = torch.norm(plan_traj - obs_pos, dim=1)
    # 如果距离小于 2.0米，产生巨大 Loss
    loss_coll = torch.relu(2.0 - dists).sum() * 100.0
    
    # Loss 2: 几何约束 (平滑性)
    # 惩罚急转弯 (二阶差分)
    vel = plan_traj[1:] - plan_traj[:-1]
    acc = vel[1:] - vel[:-1]
    loss_smooth = torch.norm(acc, dim=1).sum() * 50.0
    
    # Loss 3: 地图吸附 (Anchor Loss)
    # 尽量贴着原车道走，除非被迫避障
    # 这是一个简化版的 Map Boundary Loss
    loss_anchor = torch.norm(plan_traj - anchor, dim=1).sum() * 1.0
    
    # 总 Loss
    total_loss = loss_coll + loss_smooth + loss_anchor
    
    total_loss.backward()
    optimizer.step()
    
    # (可选) 固定起点和终点，防止整条线飘走
    with torch.no_grad():
        plan_traj[0] = anchor[0]
        plan_traj[-1] = anchor[-1]

# --- 5. 可视化结果 ---
fig, ax = nusc_map.render_layers(['drivable_area', 'lane', 'walkway'], alpha=0.5, figsize=(10, 10))

# 转换数据用于绘图
anc_x, anc_y = anchor.detach().numpy()[:, 0], anchor.detach().numpy()[:, 1]
plan_x, plan_y = plan_traj.detach().numpy()[:, 0], plan_traj.detach().numpy()[:, 1]
obs_x, obs_y = obs_pos.numpy()[0], obs_pos.numpy()[1]

# A. 画原始车道 (Anchor)
ax.plot(anc_x, anc_y, 'w--', linewidth=2, label='Centerline (Anchor)', alpha=0.7)

# B. 画障碍物
ax.plot(obs_x, obs_y, 'rX', markersize=20, markeredgecolor='black', label='Obstacle')
# 画一个红圈表示危险区域
circle = plt.Circle((obs_x, obs_y), 2.0, color='red', alpha=0.2)
ax.add_patch(circle)

# C. 画规划出来的轨迹
ax.plot(plan_x, plan_y, 'cyan', linewidth=3, label='Generated Path')
ax.scatter(plan_x[::5], plan_y[::5], color='cyan', s=20)

# 设置显示范围 (聚焦到局部)
center_x, center_y = np.mean(anc_x), np.mean(anc_y)
ax.set_xlim(center_x - 30, center_x + 30)
ax.set_ylim(center_y - 30, center_y + 30)

plt.title(f"Real-World Map Planning: Avoiding Obstacle on {map_name}")
plt.legend()
plt.show()