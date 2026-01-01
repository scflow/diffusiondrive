import math

import numpy as np
import torch

from config import (
    DT,
    LOOKAHEAD_BASE,
    LOOKAHEAD_GAIN,
    MAX_ACCEL_CMD,
    MAX_SPEED,
    MAX_STEER_CMD,
    MAX_STEER_RATE_CMD,
    SPEED_KP,
    TARGET_SPEED,
    WHEELBASE,
)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def normalize_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rollout_bicycle_numpy(x0, y0, yaw0, v0, accel_cmd, steer_rate_cmd):
    t_steps = accel_cmd.shape[0]
    states = np.zeros((t_steps + 1, 4), dtype=np.float32)
    states[0] = np.array([x0, y0, yaw0, v0], dtype=np.float32)
    steer = 0.0

    for t in range(t_steps):
        a = clamp(accel_cmd[t], -MAX_ACCEL_CMD, MAX_ACCEL_CMD)
        steer_rate = clamp(steer_rate_cmd[t], -MAX_STEER_RATE_CMD, MAX_STEER_RATE_CMD)
        steer = clamp(steer + steer_rate * DT, -MAX_STEER_CMD, MAX_STEER_CMD)

        x, y, yaw, v = states[t]
        v = max(0.0, v + a * DT)
        yaw = yaw + v / WHEELBASE * math.tan(steer) * DT
        x = x + v * math.cos(yaw) * DT
        y = y + v * math.sin(yaw) * DT
        states[t + 1] = np.array([x, y, yaw, v], dtype=np.float32)
    return states


def rollout_follow_path(ref_path, target_speed=TARGET_SPEED):
    steps = ref_path.shape[0] - 1
    states = np.zeros((steps + 1, 4), dtype=np.float32)
    accel_cmd = np.zeros((steps,), dtype=np.float32)
    steer_rate_cmd = np.zeros((steps,), dtype=np.float32)

    init_heading = math.atan2(
        ref_path[1, 1] - ref_path[0, 1], ref_path[1, 0] - ref_path[0, 0]
    )
    init_speed = np.linalg.norm(ref_path[1] - ref_path[0]) / DT
    init_speed = max(0.5, min(init_speed, MAX_SPEED))
    states[0] = np.array([ref_path[0, 0], ref_path[0, 1], init_heading, init_speed])

    seg = np.diff(ref_path, axis=0)
    seg_len = np.sqrt((seg ** 2).sum(axis=1))
    path_s = np.concatenate([[0.0], np.cumsum(seg_len)])

    steer = 0.0
    for t in range(steps):
        x, y, yaw, v = states[t]
        d2 = ((ref_path - np.array([x, y])) ** 2).sum(axis=1)
        closest = int(np.argmin(d2))
        lookahead = max(LOOKAHEAD_BASE, LOOKAHEAD_GAIN * v + LOOKAHEAD_BASE)
        target_s = min(path_s[closest] + lookahead, path_s[-1])
        target_idx = int(np.searchsorted(path_s, target_s))
        target_idx = min(target_idx, ref_path.shape[0] - 1)
        lx, ly = ref_path[target_idx]
        alpha = normalize_angle(math.atan2(ly - y, lx - x) - yaw)
        desired_steer = math.atan2(2.0 * WHEELBASE * math.sin(alpha), lookahead)
        desired_steer = clamp(desired_steer, -MAX_STEER_CMD, MAX_STEER_CMD)
        steer_rate = clamp((desired_steer - steer) / DT, -MAX_STEER_RATE_CMD, MAX_STEER_RATE_CMD)
        steer = clamp(steer + steer_rate * DT, -MAX_STEER_CMD, MAX_STEER_CMD)

        accel = clamp(SPEED_KP * (target_speed - v), -MAX_ACCEL_CMD, MAX_ACCEL_CMD)
        v = max(0.0, v + accel * DT)
        yaw = yaw + v / WHEELBASE * math.tan(steer) * DT
        x = x + v * math.cos(yaw) * DT
        y = y + v * math.sin(yaw) * DT

        states[t + 1] = np.array([x, y, yaw, v], dtype=np.float32)
        accel_cmd[t] = accel
        steer_rate_cmd[t] = steer_rate

    return states, accel_cmd, steer_rate_cmd


def rollout_bicycle_torch(init_state, accel_cmd, steer_rate_cmd):
    """
    init_state: [B, 4] -> x,y,yaw,v
    accel_cmd: [B, T]
    steer_rate_cmd: [B, T]
    """
    bsz, steps = accel_cmd.shape
    device = accel_cmd.device
    states = torch.zeros(bsz, steps + 1, 4, device=device)
    states[:, 0] = init_state
    steer = torch.zeros(bsz, device=device)

    for t in range(steps):
        a = torch.clamp(accel_cmd[:, t], -MAX_ACCEL_CMD, MAX_ACCEL_CMD)
        steer_rate = torch.clamp(steer_rate_cmd[:, t], -MAX_STEER_RATE_CMD, MAX_STEER_RATE_CMD)
        steer = torch.clamp(steer + steer_rate * DT, -MAX_STEER_CMD, MAX_STEER_CMD)

        x = states[:, t, 0]
        y = states[:, t, 1]
        yaw = states[:, t, 2]
        v = states[:, t, 3]

        v = torch.clamp(v + a * DT, min=0.0)
        yaw = yaw + v / WHEELBASE * torch.tan(steer) * DT
        x = x + v * torch.cos(yaw) * DT
        y = y + v * torch.sin(yaw) * DT

        states[:, t + 1, 0] = x
        states[:, t + 1, 1] = y
        states[:, t + 1, 2] = yaw
        states[:, t + 1, 3] = v

    return states


def expert_controls_from_polyline(anchor_local, target_traj):
    diffs = np.diff(target_traj, axis=0)
    headings = np.arctan2(diffs[:, 1], diffs[:, 0])
    headings = np.unwrap(headings)
    headings = np.concatenate([headings, headings[-1:]], axis=0)
    speeds = np.linalg.norm(diffs, axis=1) / DT
    speeds = np.clip(speeds, 0.5, MAX_SPEED)
    speeds = np.concatenate([speeds, speeds[-1:]], axis=0)

    yaw_rate = np.diff(headings) / DT
    yaw_rate = np.concatenate([yaw_rate, yaw_rate[-1:]], axis=0)
    curvature = yaw_rate / (speeds + 1e-2)
    steer = np.arctan(WHEELBASE * curvature)
    steer_rate = np.diff(steer) / DT
    steer_rate = np.concatenate([steer_rate, steer_rate[-1:]], axis=0)

    accel = np.diff(speeds) / DT
    accel = np.concatenate([accel, accel[-1:]], axis=0)

    accel = np.clip(accel, -MAX_ACCEL_CMD, MAX_ACCEL_CMD)
    steer_rate = np.clip(steer_rate, -MAX_STEER_RATE_CMD, MAX_STEER_RATE_CMD)
    return accel[:-1].astype(np.float32), steer_rate[:-1].astype(np.float32)


def simple_speed_profile(length):
    return np.full((length,), TARGET_SPEED, dtype=np.float32)
