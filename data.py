import os
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from tqdm import tqdm
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

from config import (
    DATA_ROOT,
    DATA_MODE,
    MAP_NAME,
    MAX_LANES,
    NUM_OBS,
    OBS_DIM,
    POINTS_PER_LANE,
    TRAJ_LEN,
    LANE_WIDTH,
    ANCHOR_MODE,
    CACHE_BUILD_WORKERS,
    CACHE_VERSION,
    KMEANS_ANCHOR_PATH,
    KMEANS_K,
    NUSC_STRIDE,
    NUSC_VERSION,
)
from dynamics import rollout_follow_path


def resample_polyline(coords, num_points):
    if len(coords) == 0:
        return np.zeros((num_points, 2), dtype=np.float32)
    if len(coords) == num_points:
        return coords.astype(np.float32)
    idx = np.linspace(0, len(coords) - 1, num_points).astype(np.int32)
    return coords[idx].astype(np.float32)


_NUSC = None
_MAP_CACHE = None
_KMEANS_ANCHORS = None
_KMEANS_WARNED = False


def _init_worker(dataroot, version, kmeans_path):
    global _NUSC, _MAP_CACHE, _KMEANS_ANCHORS
    _NUSC = NuScenes(version=version, dataroot=dataroot, verbose=False)
    _MAP_CACHE = {}
    _KMEANS_ANCHORS = _load_kmeans_anchors(kmeans_path)


def _build_nuscenes_sample_worker(args):
    log_token, sd_tokens = args
    nusc = _NUSC
    log = nusc.get("log", log_token)
    location = log["location"]
    nusc_map = _MAP_CACHE.get(location)
    if nusc_map is None:
        nusc_map = NuScenesMap(dataroot=DATA_ROOT, map_name=location)
        _MAP_CACHE[location] = nusc_map
    return build_nuscenes_sample(nusc, log_token, sd_tokens, nusc_map=nusc_map)


def _load_kmeans_anchors(path):
    global _KMEANS_WARNED
    if not path:
        return None
    if not os.path.exists(path):
        if not _KMEANS_WARNED:
            print(f"kmeans anchors not found: {path}, fallback to map anchors")
            _KMEANS_WARNED = True
        return None
    try:
        anchors = np.load(path)
    except Exception:
        if not _KMEANS_WARNED:
            print(f"failed to load kmeans anchors: {path}, fallback to map anchors")
            _KMEANS_WARNED = True
        return None
    if anchors.ndim != 3 or anchors.shape[1] != TRAJ_LEN or anchors.shape[2] != 2:
        if not _KMEANS_WARNED:
            print("kmeans anchors shape mismatch, fallback to map anchors")
            _KMEANS_WARNED = True
        return None
    if anchors.shape[0] < KMEANS_K:
        if not _KMEANS_WARNED:
            print("kmeans anchors count smaller than expected, fallback to map anchors")
            _KMEANS_WARNED = True
        return None
    return anchors.astype(np.float32)


def get_kmeans_anchors():
    global _KMEANS_ANCHORS
    if _KMEANS_ANCHORS is None and ANCHOR_MODE != "map":
        _KMEANS_ANCHORS = _load_kmeans_anchors(KMEANS_ANCHOR_PATH)
    return _KMEANS_ANCHORS


def select_kmeans_anchor(traj_local, anchors):
    diffs = anchors - traj_local[None, :, :]
    mse = np.mean(diffs ** 2, axis=(1, 2))
    idx = int(np.argmin(mse))
    return anchors[idx], float(mse[idx])


def choose_anchor(anchor_map, traj_local):
    if ANCHOR_MODE == "map":
        return anchor_map
    anchors = get_kmeans_anchors()
    if anchors is None:
        return anchor_map
    anchor_kmeans, kmeans_mse = select_kmeans_anchor(traj_local, anchors)
    if ANCHOR_MODE == "kmeans":
        return anchor_kmeans
    map_mse = float(np.mean((anchor_map - traj_local) ** 2))
    if kmeans_mse < map_mse:
        return anchor_kmeans
    return anchor_map


def yaw_from_quaternion(q):
    return Quaternion(q).yaw_pitch_roll[0]


def rotate_points(points, yaw):
    c = np.cos(-yaw)
    s = np.sin(-yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return points @ rot.T


def to_local(points, origin, yaw):
    return rotate_points(points - origin, yaw)


def to_world(points, origin, yaw):
    c = np.cos(yaw)
    s = np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return points @ rot.T + origin


def smooth_traj_world(traj_world):
    try:
        from scipy.signal import savgol_filter

        window = min(31, traj_world.shape[0] // 2 * 2 + 1)
        if window >= 5:
            traj_world[:, 0] = savgol_filter(
                traj_world[:, 0], window_length=window, polyorder=3
            )
            traj_world[:, 1] = savgol_filter(
                traj_world[:, 1], window_length=window, polyorder=3
            )
    except Exception:
        pass
    return traj_world


def extract_traj_local(nusc, sd_tokens):
    sd0 = nusc.get("sample_data", sd_tokens[0])
    pose0 = nusc.get("ego_pose", sd0["ego_pose_token"])
    ego_xy = np.array(pose0["translation"][:2], dtype=np.float32)
    yaw0 = yaw_from_quaternion(pose0["rotation"])

    traj_world = []
    for token in sd_tokens:
        sd = nusc.get("sample_data", token)
        pose = nusc.get("ego_pose", sd["ego_pose_token"])
        traj_world.append(pose["translation"][:2])
    traj_world = np.array(traj_world, dtype=np.float32)
    traj_world = smooth_traj_world(traj_world)
    return to_local(traj_world, ego_xy, yaw0)


def run_kmeans(data, k, max_iters, seed):
    rng = np.random.default_rng(seed)
    n = data.shape[0]
    if n < k:
        raise ValueError(f"not enough samples for k={k}, got {n}")
    centers = data[rng.choice(n, k, replace=False)].copy()

    for _ in range(max_iters):
        diff = data[:, None, :] - centers[None, :, :]
        dist = np.sum(diff * diff, axis=-1)
        labels = np.argmin(dist, axis=1)
        new_centers = centers.copy()
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                new_centers[i] = data[mask].mean(axis=0)
        shift = np.sqrt(((centers - new_centers) ** 2).sum(axis=1)).mean()
        centers = new_centers
        if shift < 1e-4:
            break
    return centers


def generate_kmeans_anchors(
    nusc, out_path, clusters=KMEANS_K, max_iters=50, max_samples=0, seed=7
):
    random.seed(seed)
    np.random.seed(seed)
    sequences = build_nuscenes_sequences(nusc)
    if max_samples and max_samples < len(sequences):
        sequences = random.sample(sequences, max_samples)

    trajs = []
    for _, sd_tokens in tqdm(sequences, desc="collect trajs", unit="seq"):
        if len(sd_tokens) < TRAJ_LEN:
            continue
        traj_local = extract_traj_local(nusc, sd_tokens)
        if traj_local.shape[0] != TRAJ_LEN:
            step = max(1, int(len(traj_local) / TRAJ_LEN))
            traj_local = traj_local[::step][:TRAJ_LEN]
        trajs.append(traj_local.reshape(-1))

    if not trajs:
        raise RuntimeError("no trajectories collected for kmeans")
    data = np.stack(trajs, axis=0)
    centers = run_kmeans(data, clusters, max_iters, seed)
    centers = centers.reshape(clusters, TRAJ_LEN, 2).astype(np.float32)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, centers)
    return out_path


def extract_map_features(nusc_map, ego_x, ego_y, radius, yaw=0.0):
    records = nusc_map.get_records_in_radius(
        ego_x, ego_y, radius, ["lane", "lane_connector"]
    )
    lane_tokens = list(records["lane"]) + list(records["lane_connector"])
    lane_tokens = lane_tokens[:MAX_LANES]

    lane_vecs = np.zeros((MAX_LANES, POINTS_PER_LANE * 2), dtype=np.float32)
    mask = np.ones((MAX_LANES,), dtype=np.bool_)

    for i, token in enumerate(lane_tokens):
        try:
            poses = nusc_map.discretize_lanes([token], resolution_meters=1.0)[token]
            coords = np.array([p[:2] for p in poses], dtype=np.float32)
            coords = coords - np.array([ego_x, ego_y], dtype=np.float32)
            if abs(yaw) > 1e-6:
                coords = rotate_points(coords, yaw)
            coords = resample_polyline(coords, POINTS_PER_LANE)
            lane_vecs[i] = coords.reshape(-1)
            mask[i] = False
        except Exception:
            continue

    if mask.all():
        mask[0] = False

    return lane_vecs, mask


def sample_anchor_from_lane(nusc_map, lane_token):
    poses = nusc_map.discretize_lanes([lane_token], resolution_meters=0.5)[lane_token]
    coords = np.array([p[:2] for p in poses], dtype=np.float32)
    if len(coords) < 2:
        raise ValueError("lane too short")

    if len(coords) < TRAJ_LEN:
        pad = np.repeat(coords[-1][None, :], TRAJ_LEN - len(coords), axis=0)
        coords = np.concatenate([coords, pad], axis=0)

    max_start = max(1, len(coords) - TRAJ_LEN)
    start = np.random.randint(0, max_start)
    anchor_world = coords[start : start + TRAJ_LEN]
    ego_world = anchor_world[0].copy()
    anchor_local = anchor_world - ego_world
    return anchor_local, anchor_world, ego_world


def compute_normals(polyline):
    diffs = np.diff(polyline, axis=0)
    tangents = np.vstack([diffs, diffs[-1]])
    norms = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-6
    tangents = tangents / norms
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    return normals


def place_obstacles(anchor_local):
    normals = compute_normals(anchor_local)
    obs = []
    obs_indices = np.linspace(10, TRAJ_LEN - 10, NUM_OBS).astype(int)
    for idx in obs_indices:
        jitter = np.random.randint(-5, 6)
        idx = int(np.clip(idx + jitter, 5, TRAJ_LEN - 5))
        lateral = random.choice([-2.0, 0.0, 2.0])
        pos = anchor_local[idx] + normals[idx] * lateral
        obs.append((pos, idx, lateral))
    obs_xy = np.stack([o[0] for o in obs], axis=0).astype(np.float32)
    meta = [(o[1], o[2]) for o in obs]
    return obs_xy, meta, normals


def synth_expert_traj(anchor_local, obs_meta, normals):
    s = np.arange(TRAJ_LEN).astype(np.float32)
    offset = np.zeros((TRAJ_LEN,), dtype=np.float32)
    for idx, lateral in obs_meta:
        if abs(lateral) < 1e-3:
            direction = 1.0
        else:
            direction = -np.sign(lateral)
        spread = 0.02
        offset += direction * 3.0 * np.exp(-spread * (s - idx) ** 2)
    traj = anchor_local + normals * offset[:, None]
    max_lat = LANE_WIDTH / 2 - 0.3
    traj = anchor_local + normals * np.clip(offset, -max_lat, max_lat)[:, None]
    return traj


def build_dynamic_obstacles(anchor_local):
    diffs = np.diff(anchor_local, axis=0)
    tangents = diffs / (np.linalg.norm(diffs, axis=1, keepdims=True) + 1e-6)
    tangents = np.vstack([tangents, tangents[-1]])

    obs_xy, meta, normals = place_obstacles(anchor_local)
    obs_vel = []
    for (idx, _), pos in zip(meta, obs_xy):
        speed = np.random.uniform(2.0, 6.0)
        direction = tangents[idx]
        vel = direction * speed
        obs_vel.append(vel)
    obs_vel = np.stack(obs_vel, axis=0).astype(np.float32)

    obs = np.zeros((NUM_OBS, OBS_DIM), dtype=np.float32)
    obs[:, 0:2] = obs_xy
    obs[:, 2:4] = obs_vel
    return obs, meta, normals


def build_batch(nusc_map, lane_tokens, batch_size):
    anchors = []
    trajs = []
    obstacles = []
    map_feats = []
    map_masks = []
    egos = []

    for _ in range(batch_size):
        token = random.choice(lane_tokens)
        anchor_local, anchor_world, ego_world = sample_anchor_from_lane(
            nusc_map, token
        )
        obs_dyn, obs_meta, normals = build_dynamic_obstacles(anchor_local)
        desired_traj = synth_expert_traj(anchor_local, obs_meta, normals)
        states, _, _ = rollout_follow_path(desired_traj)
        traj = states[:, 0:2]
        lane_vecs, mask = extract_map_features(
            nusc_map, ego_world[0], ego_world[1], 50
        )

        anchors.append(anchor_local)
        trajs.append(traj)
        obstacles.append(obs_dyn)
        map_feats.append(lane_vecs)
        map_masks.append(mask)
        egos.append(ego_world)

    anchors = torch.tensor(np.stack(anchors), dtype=torch.float32)
    trajs = torch.tensor(np.stack(trajs), dtype=torch.float32)
    obstacles = torch.tensor(np.stack(obstacles), dtype=torch.float32)
    map_feats = torch.tensor(np.stack(map_feats), dtype=torch.float32)
    map_masks = torch.tensor(np.stack(map_masks), dtype=torch.bool)
    egos = np.stack(egos)
    return anchors, trajs, obstacles, map_feats, map_masks, egos


def load_map():
    nusc_map = NuScenesMap(dataroot=DATA_ROOT, map_name=MAP_NAME)
    lane_records = nusc_map.lane
    if isinstance(lane_records, dict):
        lane_tokens = list(lane_records.keys())
    else:
        lane_tokens = [rec["token"] for rec in lane_records]
    if len(lane_tokens) == 0:
        raise RuntimeError("no lanes found in map")
    return nusc_map, lane_tokens


def load_nuscenes():
    return NuScenes(version=NUSC_VERSION, dataroot=DATA_ROOT, verbose=False)


def build_anchor_from_lane(nusc_map, ego_xy, yaw):
    def angle_diff(a, b):
        return (a - b + np.pi) % (2 * np.pi) - np.pi

    records = nusc_map.get_records_in_radius(
        ego_xy[0], ego_xy[1], 50, ["lane", "lane_connector"]
    )
    tokens = list(records["lane"]) + list(records["lane_connector"])
    if not tokens:
        token = nusc_map.get_closest_lane(ego_xy[0], ego_xy[1], radius=50)
        tokens = [token] if token else []

    best = None
    best_fallback = None
    heading_thresh = np.deg2rad(60.0)

    for token in tokens:
        if not token:
            continue
        poses = nusc_map.discretize_lanes([token], resolution_meters=1.0)[token]
        coords = np.array([p[:2] for p in poses], dtype=np.float32)
        if coords.shape[0] < 2:
            continue
        idx = int(np.argmin(np.linalg.norm(coords - ego_xy, axis=1)))
        if idx < coords.shape[0] - 1:
            vec = coords[idx + 1] - coords[idx]
        else:
            vec = coords[idx] - coords[idx - 1]
        lane_heading = float(np.arctan2(vec[1], vec[0]))
        ang = abs(angle_diff(lane_heading, yaw))
        dist = float(np.linalg.norm(coords[idx] - ego_xy))

        if best_fallback is None or dist < best_fallback[0]:
            best_fallback = (dist, coords, idx)

        if ang <= heading_thresh:
            score = dist + 5.0 * ang
            if best is None or score < best[0]:
                best = (score, coords, idx)

    chosen = best if best is not None else best_fallback
    if chosen is None:
        return np.zeros((TRAJ_LEN, 2), dtype=np.float32)

    _, coords, idx = chosen
    segment = coords[idx : idx + TRAJ_LEN]
    if segment.shape[0] < TRAJ_LEN:
        pad = np.repeat(segment[-1][None, :], TRAJ_LEN - segment.shape[0], axis=0)
        segment = np.concatenate([segment, pad], axis=0)
    return to_local(segment, ego_xy, yaw)


def build_obstacles_from_annotations(nusc, sample, ego_xy, yaw):
    obs = np.zeros((NUM_OBS, OBS_DIM), dtype=np.float32)
    candidates = []
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        category = ann["category_name"]
        if not ("vehicle" in category or "human" in category):
            continue
        pos = np.array(ann["translation"][:2], dtype=np.float32)
        pos_local = to_local(pos[None, :], ego_xy, yaw)[0]
        if abs(pos_local[1]) > 4.5:
            continue
        if pos_local[0] < -2.0:
            continue
        dist = np.linalg.norm(pos - ego_xy)
        vel = nusc.box_velocity(ann_token)[:2]
        if not np.isfinite(vel).all():
            vel = np.zeros((2,), dtype=np.float32)
        vel_local = rotate_points(np.array(vel, dtype=np.float32)[None, :], yaw)[0]
        candidates.append((dist, pos_local, vel_local))
    candidates.sort(key=lambda x: x[0])
    for i, (_, pos_local, vel_local) in enumerate(candidates[:NUM_OBS]):
        obs[i, 0:2] = pos_local
        obs[i, 2:4] = vel_local
    return obs


def collect_lidar_tokens(nusc, scene):
    sample_token = scene["first_sample_token"]
    sample = nusc.get("sample", sample_token)
    sd_token = sample["data"]["LIDAR_TOP"]
    tokens = []
    while sd_token:
        sd = nusc.get("sample_data", sd_token)
        tokens.append(sd_token)
        sd_token = sd["next"]
    return tokens


def build_nuscenes_sequences(nusc):
    sequences = []
    for scene in nusc.scene:
        sd_tokens = collect_lidar_tokens(nusc, scene)
        if len(sd_tokens) < TRAJ_LEN:
            continue
        for i in range(0, len(sd_tokens) - TRAJ_LEN, NUSC_STRIDE):
            sequences.append((scene["log_token"], sd_tokens[i : i + TRAJ_LEN]))
    return sequences


def build_nuscenes_sample(nusc, log_token, sd_tokens, nusc_map=None):
    log = nusc.get("log", log_token)
    location = log["location"]
    if nusc_map is None:
        nusc_map = NuScenesMap(dataroot=DATA_ROOT, map_name=location)

    sd0 = nusc.get("sample_data", sd_tokens[0])
    pose0 = nusc.get("ego_pose", sd0["ego_pose_token"])
    ego_xy = np.array(pose0["translation"][:2], dtype=np.float32)
    yaw0 = yaw_from_quaternion(pose0["rotation"])

    traj_world = []
    for token in sd_tokens:
        sd = nusc.get("sample_data", token)
        pose = nusc.get("ego_pose", sd["ego_pose_token"])
        traj_world.append(pose["translation"][:2])
    traj_world = np.array(traj_world, dtype=np.float32)
    traj_world = smooth_traj_world(traj_world)
    traj_local = to_local(traj_world, ego_xy, yaw0)

    anchor_map = build_anchor_from_lane(nusc_map, ego_xy, yaw0)
    anchor_local = choose_anchor(anchor_map, traj_local)
    map_feats, map_mask = extract_map_features(
        nusc_map, ego_xy[0], ego_xy[1], 50, yaw=yaw0
    )

    sample = nusc.get("sample", sd0["sample_token"])
    obstacles = build_obstacles_from_annotations(nusc, sample, ego_xy, yaw0)
    return anchor_local, traj_local, obstacles, map_feats, map_mask, ego_xy, yaw0, location


class CachedDataset(torch.utils.data.Dataset):
    def __init__(self, path, indices=None):
        data = np.load(path)
        self.anchors = data["anchors"]
        self.trajs = data["trajs"]
        self.obstacles = data["obstacles"]
        self.map_feats = data["map_feats"]
        self.map_masks = data["map_masks"]
        if indices is None:
            self.indices = np.arange(self.trajs.shape[0])
        else:
            self.indices = np.array(indices, dtype=np.int64)

    def __len__(self):
        return self.indices.shape[0]

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        return (
            torch.tensor(self.anchors[real_idx], dtype=torch.float32),
            torch.tensor(self.trajs[real_idx], dtype=torch.float32),
            torch.tensor(self.obstacles[real_idx], dtype=torch.float32),
            torch.tensor(self.map_feats[real_idx], dtype=torch.float32),
            torch.tensor(self.map_masks[real_idx], dtype=torch.bool),
        )


def build_cache(nusc_map, lane_tokens, num_samples, out_path):
    anchors = []
    trajs = []
    obstacles = []
    map_feats = []
    map_masks = []

    for _ in tqdm(range(num_samples), desc="build cache", unit="sample"):
        anchor, traj, obs, feats, masks, _ = build_batch(
            nusc_map, lane_tokens, 1
        )
        anchors.append(anchor.squeeze(0).numpy())
        trajs.append(traj.squeeze(0).numpy())
        obstacles.append(obs.squeeze(0).numpy())
        map_feats.append(feats.squeeze(0).numpy())
        map_masks.append(masks.squeeze(0).numpy())

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        cache_version=np.array([CACHE_VERSION], dtype=np.int32),
        anchors=np.stack(anchors),
        trajs=np.stack(trajs),
        obstacles=np.stack(obstacles),
        map_feats=np.stack(map_feats),
        map_masks=np.stack(map_masks),
    )
    return out_path


def build_nuscenes_cache(nusc, num_samples, out_path):
    anchors = []
    trajs = []
    obstacles = []
    map_feats = []
    map_masks = []

    sequences = build_nuscenes_sequences(nusc)
    if len(sequences) == 0:
        raise RuntimeError("no nuscenes sequences available for current TRAJ_LEN")
    if num_samples < len(sequences):
        sequences = random.sample(sequences, num_samples)

    if CACHE_BUILD_WORKERS > 1:
        with ProcessPoolExecutor(
            max_workers=CACHE_BUILD_WORKERS,
            initializer=_init_worker,
            initargs=(DATA_ROOT, NUSC_VERSION, KMEANS_ANCHOR_PATH),
        ) as executor:
            iterator = executor.map(_build_nuscenes_sample_worker, sequences)
            for anchor, traj, obs, feats, masks, _, _, _ in tqdm(
                iterator, total=len(sequences), desc="build nuscenes cache", unit="seq"
            ):
                anchors.append(anchor)
                trajs.append(traj)
                obstacles.append(obs)
                map_feats.append(feats)
                map_masks.append(masks)
    else:
        for log_token, sd_tokens in tqdm(
            sequences, desc="build nuscenes cache", unit="seq"
        ):
            anchor, traj, obs, feats, masks, _, _, _ = build_nuscenes_sample(
                nusc, log_token, sd_tokens
            )
            anchors.append(anchor)
            trajs.append(traj)
            obstacles.append(obs)
            map_feats.append(feats)
            map_masks.append(masks)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        cache_version=np.array([CACHE_VERSION], dtype=np.int32),
        anchors=np.stack(anchors),
        trajs=np.stack(trajs),
        obstacles=np.stack(obstacles),
        map_feats=np.stack(map_feats),
        map_masks=np.stack(map_masks),
    )
    return out_path


def cache_is_compatible(cache_path):
    try:
        data = np.load(cache_path)
    except Exception:
        return False
    required = ["anchors", "trajs", "obstacles", "map_feats", "map_masks", "cache_version"]
    if not all(k in data for k in required):
        return False
    if int(data["cache_version"][0]) != CACHE_VERSION:
        return False
    if data["trajs"].shape[1] != TRAJ_LEN:
        return False
    if data["obstacles"].shape[-1] != OBS_DIM:
        return False
    if data["map_feats"].shape[1] != MAX_LANES:
        return False
    if data["map_feats"].shape[2] != POINTS_PER_LANE * 2:
        return False
    return True


def load_or_build_cache(nusc_map, lane_tokens, nusc, num_samples, out_path, mode):
    if os.path.exists(out_path) and cache_is_compatible(out_path):
        return out_path, False
    if mode == "nuscenes":
        return build_nuscenes_cache(nusc, num_samples, out_path), True
    return build_cache(nusc_map, lane_tokens, num_samples, out_path), True


class OnTheFlyDataset(torch.utils.data.IterableDataset):
    def __init__(self, nusc_map, lane_tokens, num_samples):
        super().__init__()
        self.nusc_map = nusc_map
        self.lane_tokens = lane_tokens
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        for _ in range(self.num_samples):
            anchor, traj, obs, feats, masks, _ = build_batch(
                self.nusc_map, self.lane_tokens, 1
            )
            yield (
                anchor.squeeze(0),
                traj.squeeze(0),
                obs.squeeze(0),
                feats.squeeze(0),
                masks.squeeze(0),
            )
