import math

import torch

from config import (
    DT,
    LANE_WIDTH,
    MAX_ACCEL,
    MAX_SPEED,
    MAX_STEER,
    MAX_STEER_RATE,
    SAFE_RADIUS,
    W_BICYCLE,
    W_LANE,
    W_OBS,
    W_RECON,
    W_SMOOTH,
    WHEELBASE,
)


def angle_diff(a, b):
    diff = a - b
    return torch.remainder(diff + math.pi, 2 * math.pi) - math.pi


def compute_kinematics(traj):
    delta = traj[:, 1:] - traj[:, :-1]
    d2 = (delta ** 2).sum(dim=-1)
    speed = torch.sqrt(d2 + 1e-6) / DT
    dx = delta[..., 0]
    dy = delta[..., 1]
    near_zero = d2 < 1e-6
    dx = torch.where(near_zero, torch.ones_like(dx), dx)
    dy = torch.where(near_zero, torch.zeros_like(dy), dy)
    heading = torch.atan2(dy, dx)
    heading_rate = angle_diff(heading[:, 1:], heading[:, :-1]) / DT
    speed_mid = speed[:, 1:]
    curvature = heading_rate / (speed_mid + 1e-4)
    steer = torch.atan(WHEELBASE * curvature)
    accel = (speed[:, 1:] - speed[:, :-1]) / DT
    return speed, accel, steer


def obstacle_loss(traj, obstacles):
    bsz, t_steps, _ = traj.shape
    t = torch.arange(t_steps, device=traj.device).view(1, t_steps, 1, 1) * DT
    obs_pos = obstacles[:, None, :, 0:2] + obstacles[:, None, :, 2:4] * t
    diff = traj[:, :, None, :] - obs_pos
    d2 = (diff ** 2).sum(dim=-1)
    return torch.relu(SAFE_RADIUS ** 2 - d2).mean()


def smoothness_loss(traj):
    vel = traj[:, 1:] - traj[:, :-1]
    acc = vel[:, 1:] - vel[:, :-1]
    return torch.mean((acc ** 2).sum(dim=-1))


def bicycle_constraints_loss(traj):
    speed, accel, steer = compute_kinematics(traj)
    steer_rate = torch.abs(steer[:, 1:] - steer[:, :-1]) / DT

    loss_speed = torch.relu(speed - MAX_SPEED).mean()
    loss_accel = torch.relu(torch.abs(accel) - MAX_ACCEL).mean()
    loss_steer = torch.relu(torch.abs(steer) - MAX_STEER).mean()
    loss_steer_rate = torch.relu(steer_rate - MAX_STEER_RATE).mean()

    return loss_speed + loss_accel + loss_steer + loss_steer_rate


def lane_boundary_loss(traj, anchor):
    diff = traj[:, :, None, :] - anchor[:, None, :, :]
    d2 = (diff ** 2).sum(dim=-1)
    min_d2, _ = torch.min(d2, dim=-1)
    return torch.relu(min_d2 - (LANE_WIDTH / 2) ** 2).mean()




def compute_losses(pred_traj, target_traj, anchor, obstacles, aux_scale=1.0):
    pred_traj = torch.nan_to_num(pred_traj, nan=0.0, posinf=1e6, neginf=-1e6)
    loss_recon = torch.mean((pred_traj - target_traj) ** 2)
    loss_smooth = smoothness_loss(pred_traj)
    loss_obs = obstacle_loss(pred_traj, obstacles)
    loss_bicycle = bicycle_constraints_loss(pred_traj)
    loss_lane = lane_boundary_loss(pred_traj, anchor)

    total = (
        W_RECON * loss_recon
        + aux_scale * W_SMOOTH * loss_smooth
        + aux_scale * W_OBS * loss_obs
        + aux_scale * W_BICYCLE * loss_bicycle
        + aux_scale * W_LANE * loss_lane
    )
    return total, {
        "recon": loss_recon.item(),
        "smooth": loss_smooth.item(),
        "obs": loss_obs.item(),
        "bicycle": loss_bicycle.item(),
        "lane": loss_lane.item(),
    }
