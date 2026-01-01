from nuscenes.map_expansion.map_api import NuScenesMap
import matplotlib.pyplot as plt

# --- 1. 配置路径 ---
# 请确保这里路径正确，且 maps 文件夹结构是我上一条回答里建议的那样
dataroot = "/home/one/src/diffusiondrive/nuscenes-mini" 

# --- 2. 加载地图 ---
try:
    nusc_map = NuScenesMap(dataroot=dataroot, map_name='singapore-onenorth')
except FileNotFoundError as e:
    print(f"错误：找不到地图文件。请检查 {dataroot} 下的 maps 文件夹结构。")
    print("提示：你需要把 expansion 文件夹下的 .json 文件放到 maps/expansion/ 里面。")
    raise e

# --- 3. 可视化：画出所有车道 ---
# --- 修正代码：手动指定安全图层 ---
# 我们只渲染几个关键的图层，避开报错的 'line'
safe_layers = [
    'drivable_area',    # 可行驶区域 (最重要)
    'lane',             # 车道
    'road_segment',     # 路段
    'ped_crossing',     # 人行横道
    'walkway',          # 人行道
    'stop_line',        # 停止线
    'road_divider',     # 道路分隔线
    'lane_divider'      # 车道分隔线
]

# 过滤掉当前地图中不存在的图层，防止报错
valid_layers = [l for l in safe_layers if l in nusc_map.layer_names]

fig, ax = nusc_map.render_layers(valid_layers, alpha=0.5, figsize=(10, 10))

# --- 4. 核心功能：查找最近的车道 (Anchor) ---
# 假设车在某个位置 (x, y)
my_x, my_y = 300, 1200 
ax.plot(my_x, my_y, 'r*', markersize=20, label='Ego Car')

# 查找半径 50米 内最近的车道记录
nearest_lane_token = nusc_map.get_closest_lane(my_x, my_y, radius=50)

if nearest_lane_token:
    print(f"找到最近的车道 ID: {nearest_lane_token}")
    
    # 获取车道中心线的坐标点
    # discretize_lanes 返回一个字典: {token: List[(x,y,z,heading), ...]}
    pose_data = nusc_map.discretize_lanes([nearest_lane_token], resolution_meters=1.0)
    lane_poses = pose_data[nearest_lane_token]
    
    # 提取 (x, y) 用于绘图和作为 Anchor
    lane_coords = [pose[:2] for pose in lane_poses]
    
    # 在图上把这条最近的车道高亮显示
    # 注意：render_record 也不接受 ax 参数 (视版本而定)，它通常画在当前的 plt 上
    # 或者我们手动把点画上去，这样最稳妥
    xs = [p[0] for p in lane_coords]
    ys = [p[1] for p in lane_coords]
    ax.plot(xs, ys, color='yellow', linewidth=3, label='Nearest Lane (Anchor)')
    
else:
    print("附近没有找到车道")

plt.title("NuScenes HD Map: Lanes & Drivable Area")
plt.legend()
plt.show()