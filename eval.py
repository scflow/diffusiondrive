import os
import random
import re
import time

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.transforms as transforms
import warnings

try:
    from shapely.errors import ShapelyDeprecationWarning

    warnings.filterwarnings("ignore", category=ShapelyDeprecationWarning)
except Exception:
    pass

from config import (
    ANCHOR_GUIDANCE,
    DATA_MODE,
    DATA_ROOT,
    DEVICE,
    DIFFUSION_STEPS,
    DT,
    EVAL_CKPT,
    EVAL_USE_GT_INIT,
    GUIDANCE_ON,
    GUIDANCE_SCALE,
    GUIDANCE_SIGMA,
    CKPT_DIR,
    CKPT_NAME,
    NORM_SCALE,
    MAX_SPEED,
    SAMPLE_START_STEP,
    SAFE_RADIUS,
    TARGET_SPEED,
    VIRTUAL_OBS_ON,
    VIRTUAL_OBS_IDX,
    VIRTUAL_OBS_X,
    VIRTUAL_OBS_Y,
    VIRTUAL_OBS_USE_ANCHOR,
)
from data import (
    build_batch,
    build_nuscenes_sample,
    build_nuscenes_sequences,
    to_world,
)
from nuscenes.map_expansion.map_api import NuScenesMap
from diffusion import DDPMScheduler, DDPMSampler


def guidance_obstacle_loss(traj_real, obstacles_real):
    diff = traj_real[:, :, None, :] - obstacles_real[:, None, :, 0:2]
    d = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-6)
    min_d = d.min(dim=1).values
    min_d = min_d.min(dim=1).values
    sigma = max(GUIDANCE_SIGMA, 1e-3)
    return F.softplus((SAFE_RADIUS - min_d) / sigma).mean()


def init_state_from_traj(traj):
    delta = traj[:, 1] - traj[:, 0]
    yaw0 = torch.atan2(delta[:, 1], delta[:, 0])
    v0 = torch.norm(delta, dim=-1) / DT
    v0 = torch.clamp(v0, min=0.0, max=MAX_SPEED)
    x0 = traj[:, 0, 0]
    y0 = traj[:, 0, 1]
    return torch.stack([x0, y0, yaw0, v0], dim=-1)


def init_state_from_anchor(anchor, speed):
    delta = anchor[:, 1] - anchor[:, 0]
    yaw0 = torch.atan2(delta[:, 1], delta[:, 0])
    v0 = torch.full_like(yaw0, speed)
    x0 = torch.zeros_like(yaw0)
    y0 = torch.zeros_like(yaw0)
    return torch.stack([x0, y0, yaw0, v0], dim=-1)


def resolve_ckpt_path():
    if EVAL_CKPT:
        if os.path.exists(EVAL_CKPT):
            return EVAL_CKPT
        raise FileNotFoundError(f"EVAL_CKPT not found: {EVAL_CKPT}")

    last_default = os.path.join(CKPT_DIR, "last.ckpt")
    if os.path.exists(last_default):
        return last_default

    last_named = os.path.join(CKPT_DIR, f"{CKPT_NAME}-last.ckpt")
    if os.path.exists(last_named):
        return last_named

    candidates = [
        os.path.join(CKPT_DIR, f) for f in os.listdir(CKPT_DIR) if f.endswith(".ckpt")
    ]
    if not candidates:
        raise FileNotFoundError("no checkpoints found, train first or set EVAL_CKPT")

    best = None
    for path in candidates:
        match = re.search(r"val_loss=([0-9.]+)", os.path.basename(path))
        if not match:
            continue
        val = float(match.group(1))
        if best is None or val < best[0]:
            best = (val, path)
    if best is not None:
        return best[1]

    return max(candidates, key=os.path.getmtime)


def inject_virtual_obstacle(obs_real, anchor_real):
    if not VIRTUAL_OBS_ON:
        return obs_real
    obs_real = obs_real.clone()
    if VIRTUAL_OBS_USE_ANCHOR:
        idx = min(VIRTUAL_OBS_IDX, anchor_real.shape[1] - 1)
        obs_real[:, 0, 0:2] = anchor_real[:, idx]
        obs_real[:, 0, 1] += VIRTUAL_OBS_Y
    else:
        obs_real[:, 0, 0] = VIRTUAL_OBS_X
        obs_real[:, 0, 1] = VIRTUAL_OBS_Y
    obs_real[:, 0, 2] = 0.0
    obs_real[:, 0, 3] = 0.0
    return obs_real


def denoise_loop(
    model,
    traj_init,
    anchor,
    obstacles_norm,
    obstacles_real,
    map_feats,
    map_mask,
    sampler,
    start_step,
    init_state,
):
    traj = traj_init
    for t in reversed(range(start_step + 1)):
        t_tensor = torch.full((traj.shape[0],), t, device=traj.device, dtype=torch.long)
        t_float = t_tensor.float() / sampler.num_timesteps
        traj = traj.detach().requires_grad_(GUIDANCE_ON)
        pred_x0 = model(
            traj, t_float, map_feats, anchor, obstacles_norm, map_mask, init_state
        )

        if GUIDANCE_ON:
            pred_x0_real = pred_x0 * NORM_SCALE
            loss = guidance_obstacle_loss(pred_x0_real, obstacles_real)
            grad_x0 = torch.autograd.grad(
                loss,
                pred_x0,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )[0]
            if grad_x0 is not None:
                pred_x0 = pred_x0 - GUIDANCE_SCALE * grad_x0

        pred_x0 = (1.0 - ANCHOR_GUIDANCE) * pred_x0 + ANCHOR_GUIDANCE * anchor
        traj = sampler.step(pred_x0, t, traj)
    return traj


def render_examples(nusc_map, lane_tokens, model):
    print("Rendering a few scenes...")
    model = model.to(DEVICE)
    model.eval()
    anchors, trajs, obstacles, map_feats, map_masks, egos = build_batch(
        nusc_map, lane_tokens, 3
    )
    anchors = anchors.to(DEVICE)
    obstacles = obstacles.to(DEVICE)
    map_feats = map_feats.to(DEVICE)
    map_masks = map_masks.to(DEVICE)
    init_state = init_state_from_traj(trajs.to(DEVICE))

    anchors_norm = anchors / NORM_SCALE
    map_feats_norm = map_feats / NORM_SCALE
    obstacles_norm = obstacles.clone()
    obstacles_norm[..., :2] = obstacles_norm[..., :2] / NORM_SCALE
    obstacles_real = inject_virtual_obstacle(obstacles, anchors)
    obstacles_norm = obstacles_real.clone()
    obstacles_norm[..., :2] = obstacles_norm[..., :2] / NORM_SCALE
    scheduler = DDPMScheduler(num_timesteps=DIFFUSION_STEPS)
    sampler = DDPMSampler(scheduler)
    t_tensor = torch.full((anchors.shape[0],), SAMPLE_START_STEP, device=DEVICE, dtype=torch.long)
    noise = torch.randn_like(anchors_norm)
    noisy = scheduler.add_noise(anchors_norm, noise, t_tensor)
    ctx = torch.enable_grad() if GUIDANCE_ON else torch.no_grad()
    with ctx:
        gen = denoise_loop(
            model,
            noisy,
            anchors_norm,
            obstacles_norm,
            obstacles_real,
            map_feats_norm,
            map_masks,
            sampler,
            SAMPLE_START_STEP,
            init_state,
        )

    for i in range(3):
        ego = egos[i]
        fig, ax = nusc_map.render_layers(
            ["drivable_area", "lane", "walkway"], alpha=0.5, figsize=(8, 8)
        )
        anc = anchors[i].cpu().numpy() + ego
        gt = trajs[i].cpu().numpy() + ego
        pred = (gen[i] * NORM_SCALE).cpu().numpy() + ego
        obs = obstacles_real[i].cpu().numpy()
        obs_xy = obs[:, 0:2] + ego

        ax.plot(anc[:, 0], anc[:, 1], "w--", linewidth=2, alpha=0.6, label="Anchor")
        ax.plot(gt[:, 0], gt[:, 1], "g-", linewidth=2, alpha=0.8, label="Expert")
        ax.plot(pred[:, 0], pred[:, 1], "c-", linewidth=3, label="Diffusion")
        ax.scatter(obs_xy[:, 0], obs_xy[:, 1], c="red", s=80, edgecolors="black", label="Obs")
        if VIRTUAL_OBS_ON:
            circle = patches.Circle(
                (obs_xy[0, 0], obs_xy[0, 1]),
                radius=SAFE_RADIUS,
                edgecolor="red",
                facecolor="none",
                linewidth=1.5,
                alpha=0.7,
            )
            ax.add_patch(circle)

        draw_start_end(ax, pred, color="#00bcd4")
        center = anc[0]
        ax.set_xlim(center[0] - 40, center[0] + 40)
        ax.set_ylim(center[1] - 40, center[1] + 40)
        ax.set_title(f"DiffusionDrive Advanced Scene {i+1}")
        ax.legend()
        os.makedirs("checkpoints/figures", exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join("checkpoints", "figures", f"scene_{i+1}_{ts}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()


def render_examples_nuscenes(nusc, model, num_examples=3):
    print("Rendering a few nuscenes scenes...")
    model = model.to(DEVICE)
    model.eval()
    sequences = build_nuscenes_sequences(nusc)
    if len(sequences) == 0:
        print("no sequences available for rendering")
        return
    samples = random.sample(sequences, min(num_examples, len(sequences)))

    for i, (log_token, sd_tokens) in enumerate(samples):
        (
            anchor,
            traj,
            obs,
            map_feats,
            map_mask,
            ego_xy,
            yaw0,
            location,
        ) = build_nuscenes_sample(nusc, log_token, sd_tokens)

        anchor_t = torch.tensor(anchor, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        traj_t = torch.tensor(traj, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        map_feats_t = torch.tensor(map_feats, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        map_mask_t = torch.tensor(map_mask, dtype=torch.bool, device=DEVICE).unsqueeze(0)
        if EVAL_USE_GT_INIT:
            init_state = init_state_from_traj(traj_t)
        else:
            init_state = init_state_from_anchor(anchor_t, TARGET_SPEED)
        anchor_norm = anchor_t / NORM_SCALE
        obs_real = inject_virtual_obstacle(obs_t, anchor_t)
        obs_norm = obs_real.clone()
        obs_norm[..., :2] = obs_norm[..., :2] / NORM_SCALE
        map_feats_norm = map_feats_t / NORM_SCALE
        scheduler = DDPMScheduler(num_timesteps=DIFFUSION_STEPS)
        sampler = DDPMSampler(scheduler)
        t_tensor = torch.full((anchor_norm.shape[0],), SAMPLE_START_STEP, device=DEVICE, dtype=torch.long)
        noise = torch.randn_like(anchor_norm)
        noisy = scheduler.add_noise(anchor_norm, noise, t_tensor)
        ctx = torch.enable_grad() if GUIDANCE_ON else torch.no_grad()
        with ctx:
            pred_traj = denoise_loop(
                model,
                noisy,
                anchor_norm,
                obs_norm,
                obs_real,
                map_feats_norm,
                map_mask_t,
                sampler,
                SAMPLE_START_STEP,
                init_state,
            )[0]
        pred_traj = (pred_traj * NORM_SCALE).detach().cpu().numpy()

        anc_world = to_world(anchor, ego_xy, yaw0)
        gt_world = to_world(traj, ego_xy, yaw0)
        pred_world = to_world(pred_traj, ego_xy, yaw0)
        obs_world = to_world(obs_real[0, :, 0:2].cpu().numpy(), ego_xy, yaw0)

        nusc_map = NuScenesMap(dataroot=DATA_ROOT, map_name=location)
        fig, ax = nusc_map.render_layers(
            ["drivable_area", "lane", "walkway"], alpha=0.5, figsize=(8, 8)
        )
        ax.plot(anc_world[:, 0], anc_world[:, 1], "w--", linewidth=2, alpha=0.6, label="Anchor")
        ax.plot(gt_world[:, 0], gt_world[:, 1], "g-", linewidth=2, alpha=0.8, label="Expert")
        ax.plot(pred_world[:, 0], pred_world[:, 1], "c-", linewidth=3, label="Diffusion")
        ax.scatter(obs_world[:, 0], obs_world[:, 1], c="red", s=80, edgecolors="black", label="Obs")
        if VIRTUAL_OBS_ON:
            circle = patches.Circle(
                (obs_world[0, 0], obs_world[0, 1]),
                radius=SAFE_RADIUS,
                edgecolor="red",
                facecolor="none",
                linewidth=1.5,
                alpha=0.7,
            )
            ax.add_patch(circle)

        draw_start_end(ax, pred_world, color="#00bcd4")
        center = anc_world[0]
        ax.set_xlim(center[0] - 40, center[0] + 40)
        ax.set_ylim(center[1] - 40, center[1] + 40)
        ax.set_title(f"NuScenes Scene {i+1}")
        ax.legend()
        os.makedirs("checkpoints/figures", exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(
            "checkpoints", "figures", f"nuscenes_scene_{i+1}_{location}_{ts}.png"
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        # plt.show()


def draw_start_end(ax, traj_world, color="#22aa22"):
    if traj_world.shape[0] < 2:
        return
    start = traj_world[0]
    end = traj_world[-1]
    heading = float(
        torch.atan2(
            torch.tensor(traj_world[1, 1] - traj_world[0, 1]),
            torch.tensor(traj_world[1, 0] - traj_world[0, 0]),
        ).item()
    )
    length = 4.5
    width = 2.0
    rect = patches.Rectangle(
        (-length / 2, -width / 2),
        length,
        width,
        facecolor=color,
        edgecolor="black",
        alpha=0.5,
    )
    transform = transforms.Affine2D().rotate(heading).translate(start[0], start[1])
    rect.set_transform(transform + ax.transData)
    ax.add_patch(rect)
    ax.scatter(end[0], end[1], marker="X", s=80, c=color, edgecolors="black", label="End")


def main():
    from model import DiffusionDriveTransformer

    ckpt_path = resolve_ckpt_path()
    print(f"loading checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=DEVICE)
    state = payload.get("state_dict", payload)
    model = DiffusionDriveTransformer().to(DEVICE)
    model.load_state_dict({k.replace("model.", ""): v for k, v in state.items()}, strict=False)

    if DATA_MODE == "nuscenes":
        from data import load_nuscenes

        nusc = load_nuscenes()
        render_examples_nuscenes(nusc, model)
    else:
        from data import load_map

        nusc_map, lane_tokens = load_map()
        render_examples(nusc_map, lane_tokens, model)


if __name__ == "__main__":
    main()
