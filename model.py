import torch
import torch.nn as nn

from config import (
    D_MODEL,
    MAX_ACCEL_CMD,
    MAX_LANES,
    MAX_STEER_RATE_CMD,
    N_HEAD,
    N_LAYERS,
    NORM_SCALE,
    NUM_OBS,
    OBS_DIM,
    POINTS_PER_LANE,
    TRAJ_LEN,
)
from dynamics import rollout_bicycle_torch


class DiffusionDriveTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        map_in = POINTS_PER_LANE * 2

        self.map_embed = nn.Sequential(
            nn.Linear(map_in, D_MODEL),
            nn.LayerNorm(D_MODEL),
            nn.Mish(),
        )
        self.anchor_embed = nn.Sequential(
            nn.Linear(2, D_MODEL),
            nn.LayerNorm(D_MODEL),
            nn.Mish(),
        )
        self.traj_embed = nn.Sequential(
            nn.Linear(2, D_MODEL),
            nn.LayerNorm(D_MODEL),
            nn.Mish(),
        )
        self.time_embed = nn.Sequential(
            nn.Linear(1, D_MODEL),
            nn.Mish(),
            nn.Linear(D_MODEL, D_MODEL),
        )
        self.obs_embed = nn.Sequential(
            nn.Linear(OBS_DIM * NUM_OBS, D_MODEL),
            nn.Mish(),
            nn.Linear(D_MODEL, D_MODEL),
        )

        self.map_pos = nn.Parameter(torch.zeros(MAX_LANES, D_MODEL))
        self.anchor_pos = nn.Parameter(torch.zeros(TRAJ_LEN, D_MODEL))
        self.traj_pos = nn.Parameter(torch.zeros(TRAJ_LEN, D_MODEL))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEAD, batch_first=True
        )
        self.map_encoder = nn.TransformerEncoder(encoder_layer, num_layers=N_LAYERS)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=D_MODEL, nhead=N_HEAD, batch_first=True
        )
        self.traj_decoder = nn.TransformerDecoder(decoder_layer, num_layers=N_LAYERS)

        self.out_head = nn.Linear(D_MODEL, 2)

    def forward(self, x_noisy, t, map_features, anchor, obstacles, map_pad_mask, init_state):
        if map_pad_mask is not None and map_pad_mask.all(dim=1).any():
            map_pad_mask = map_pad_mask.clone()
            all_masked = map_pad_mask.all(dim=1)
            map_pad_mask[all_masked, 0] = False
        map_emb = self.map_embed(map_features) + self.map_pos[None, :, :]
        memory_map = self.map_encoder(map_emb, src_key_padding_mask=map_pad_mask)

        anchor_emb = self.anchor_embed(anchor) + self.anchor_pos[None, :, :]

        memory = torch.cat([memory_map, anchor_emb], dim=1)

        mem_pad = torch.cat(
            [
                map_pad_mask,
                torch.zeros(
                    (map_pad_mask.shape[0], TRAJ_LEN),
                    device=map_pad_mask.device,
                    dtype=torch.bool,
                ),
            ],
            dim=1,
        )

        seq_len = x_noisy.shape[1]
        traj_emb = self.traj_embed(x_noisy) + self.traj_pos[None, :seq_len, :]

        t_emb = self.time_embed(t.view(-1, 1)).unsqueeze(1)
        obs_emb = self.obs_embed(obstacles.view(obstacles.shape[0], -1)).unsqueeze(1)
        traj_emb = traj_emb + t_emb + obs_emb

        out = self.traj_decoder(
            tgt=traj_emb, memory=memory, memory_key_padding_mask=mem_pad
        )
        raw_ctrl = self.out_head(out)
        accel_cmd = torch.tanh(raw_ctrl[..., 0]) * MAX_ACCEL_CMD
        steer_rate_cmd = torch.tanh(raw_ctrl[..., 1]) * MAX_STEER_RATE_CMD
        states = rollout_bicycle_torch(init_state, accel_cmd, steer_rate_cmd)
        traj_real = states[:, 1 : seq_len + 1, 0:2]
        return traj_real / NORM_SCALE
