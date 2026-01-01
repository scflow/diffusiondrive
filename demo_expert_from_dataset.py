import random

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.transforms as transforms
import numpy as np
from nuscenes.map_expansion.map_api import NuScenesMap


def draw_start_end(ax, traj_world, color="#22aa22"):
    if traj_world.shape[0] < 2:
        return
    start = traj_world[0]
    end = traj_world[-1]
    heading = float(
        np.arctan2(traj_world[1, 1] - traj_world[0, 1], traj_world[1, 0] - traj_world[0, 0])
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

from config import DATA_ROOT, NUSC_VERSION, NUM_OBS
from data import build_nuscenes_sample, build_nuscenes_sequences, load_nuscenes, to_world


def main():
    nusc = load_nuscenes()
    sequences = build_nuscenes_sequences(nusc)
    if not sequences:
        raise RuntimeError("no sequences found")

    log_token, sd_tokens = random.choice(sequences)
    anchor, traj, obstacles, map_feats, map_mask, ego_xy, yaw0, location = build_nuscenes_sample(
        nusc, log_token, sd_tokens
    )

    anc_world = to_world(anchor, ego_xy, yaw0)
    traj_world = to_world(traj, ego_xy, yaw0)
    obs_world = to_world(obstacles[:, 0:2], ego_xy, yaw0)

    print("anchor", anc_world.shape)
    print("traj", traj_world.shape)
    print("obstacles", obs_world.shape)

    nusc_map = NuScenesMap(dataroot=DATA_ROOT, map_name=location)
    fig, ax = nusc_map.render_layers(
        ["drivable_area", "lane", "walkway"], alpha=0.5, figsize=(8, 8)
    )

    ax.plot(anc_world[:, 0], anc_world[:, 1], "w--", linewidth=2, alpha=0.6, label="Anchor")
    ax.plot(traj_world[:, 0], traj_world[:, 1], "g-", linewidth=2, alpha=0.8, label="Expert")
    if np.any(obs_world):
        ax.scatter(obs_world[:, 0], obs_world[:, 1], c="red", s=80, edgecolors="black", label="Obs")

    draw_start_end(ax, traj_world, color="#22aa22")
    center = anc_world[0]
    ax.set_xlim(center[0] - 40, center[0] + 40)
    ax.set_ylim(center[1] - 40, center[1] + 40)
    ax.set_title("NuScenes Expert Trajectory + Obstacles")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
