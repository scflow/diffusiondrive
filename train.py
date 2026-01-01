import os

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from config import (
    ACCUMULATE_GRAD,
    ANOMALY_DETECT,
    BATCH_SIZE,
    CACHE_PATH,
    CACHE_SAMPLES,
    CKPT_DIR,
    CKPT_NAME,
    DATA_MODE,
    DEVICE,
    DIFFUSION_STEPS,
    DT,
    GRAD_CLIP,
    LOG_EVERY,
    LR,
    LOSS_WARMUP_STEPS,
    NORM_SCALE,
    MAX_SPEED,
    MAX_EPOCHS,
    NUM_WORKERS,
    PRECISION,
    RESUME_PATH,
    SANITY_CHECK,
    USE_CACHE,
    USE_TENSORBOARD,
    TB_LOGDIR,
    ANCHOR_MODE,
    KMEANS_ANCHOR_PATH,
    KMEANS_K,
    KMEANS_MAX_ITERS,
    VAL_SPLIT,
)
from data import CachedDataset, OnTheFlyDataset, generate_kmeans_anchors, load_or_build_cache
from diffusion import DDPMScheduler
from losses import compute_losses
from model import DiffusionDriveTransformer


def init_state_from_traj(traj):
    delta = traj[:, 1] - traj[:, 0]
    yaw0 = torch.atan2(delta[:, 1], delta[:, 0])
    v0 = torch.norm(delta, dim=-1) / DT
    v0 = torch.clamp(v0, min=0.0, max=MAX_SPEED)
    x0 = traj[:, 0, 0]
    y0 = traj[:, 0, 1]
    return torch.stack([x0, y0, yaw0, v0], dim=-1)


def is_checkpoint_compatible(ckpt_path, model):
    try:
        payload = torch.load(ckpt_path, map_location="cpu")
    except Exception:
        return False
    state = payload.get("state_dict")
    if not state:
        return False
    model_state = model.state_dict()
    for k, v in state.items():
        k = k.replace("model.", "")
        if k in model_state and model_state[k].shape != v.shape:
            return False
    return True


class DiffusionDriveLit(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = DiffusionDriveTransformer()
        self.scheduler = DDPMScheduler(num_timesteps=DIFFUSION_STEPS)
        self._step_counter = 0

    def training_step(self, batch, batch_idx):
        anchors, trajs, obstacles, map_feats, map_masks = batch
        anchors_norm = anchors / NORM_SCALE
        trajs_norm = trajs / NORM_SCALE
        map_feats_norm = map_feats / NORM_SCALE
        obstacles_norm = obstacles.clone()
        obstacles_norm[..., :2] = obstacles_norm[..., :2] / NORM_SCALE

        bsz = trajs.shape[0]
        timesteps = torch.randint(
            0, self.scheduler.num_timesteps, (bsz,), device=self.device
        )
        noise = torch.randn_like(trajs_norm)
        x_t = self.scheduler.add_noise(trajs_norm, noise, timesteps)
        t_float = timesteps.float() / self.scheduler.num_timesteps
        init_state = init_state_from_traj(trajs)
        pred_traj_norm = self.model(
            x_t,
            t_float,
            map_feats_norm,
            anchors_norm,
            obstacles_norm,
            map_masks,
            init_state,
        )
        pred_traj = pred_traj_norm * NORM_SCALE
        aux_scale = min(1.0, self.global_step / max(1, LOSS_WARMUP_STEPS))
        loss, items = compute_losses(
            pred_traj, trajs, anchors, obstacles, aux_scale=aux_scale
        )

        if SANITY_CHECK and (self._step_counter % LOG_EVERY == 0):
            self._log_sanity(loss, items, pred_traj, trajs)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        for k, v in items.items():
            self.log(f"train/{k}", v, on_step=True, on_epoch=False, prog_bar=False)
        self.log("train/aux_scale", aux_scale, on_step=True, on_epoch=False, prog_bar=False)
        self._step_counter += 1
        return loss

    def validation_step(self, batch, batch_idx):
        anchors, trajs, obstacles, map_feats, map_masks = batch
        anchors_norm = anchors / NORM_SCALE
        trajs_norm = trajs / NORM_SCALE
        map_feats_norm = map_feats / NORM_SCALE
        obstacles_norm = obstacles.clone()
        obstacles_norm[..., :2] = obstacles_norm[..., :2] / NORM_SCALE

        bsz = trajs.shape[0]
        timesteps = torch.randint(
            0, self.scheduler.num_timesteps, (bsz,), device=self.device
        )
        noise = torch.randn_like(trajs_norm)
        x_t = self.scheduler.add_noise(trajs_norm, noise, timesteps)
        t_float = timesteps.float() / self.scheduler.num_timesteps
        init_state = init_state_from_traj(trajs)
        pred_traj_norm = self.model(
            x_t,
            t_float,
            map_feats_norm,
            anchors_norm,
            obstacles_norm,
            map_masks,
            init_state,
        )
        pred_traj = pred_traj_norm * NORM_SCALE
        loss, items = compute_losses(
            pred_traj, trajs, anchors, obstacles, aux_scale=1.0
        )

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        for k, v in items.items():
            self.log(f"val/{k}", v, on_step=False, on_epoch=True, prog_bar=False)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=LR)

    def _log_sanity(self, loss, items, pred_traj, target_traj):
        if not torch.isfinite(loss):
            self.print("sanity: loss is non-finite")
        if not torch.isfinite(pred_traj).all():
            self.print("sanity: pred_traj has non-finite values")
        if not torch.isfinite(target_traj).all():
            self.print("sanity: target_traj has non-finite values")

        stats = {
            "pred_abs_max": pred_traj.abs().max().item(),
            "pred_mean": pred_traj.mean().item(),
            "target_abs_max": target_traj.abs().max().item(),
            "target_mean": target_traj.mean().item(),
        }
        msg = "sanity: " + " ".join([f"{k}={v:.4f}" for k, v in stats.items()])
        self.print(msg)


class DiffusionDriveDataModule(pl.LightningDataModule):
    def __init__(self, nusc_map, lane_tokens, nusc=None):
        super().__init__()
        self.nusc_map = nusc_map
        self.lane_tokens = lane_tokens
        self.nusc = nusc
        self.cache_path = None
        self.rebuilt_cache = False

    def setup(self, stage=None):
        if DATA_MODE == "nuscenes" and not USE_CACHE:
            raise RuntimeError("nuscenes mode requires USE_CACHE=True")
        if USE_CACHE:
            self.cache_path, self.rebuilt_cache = load_or_build_cache(
                self.nusc_map, self.lane_tokens, self.nusc, CACHE_SAMPLES, CACHE_PATH, DATA_MODE
            )
            dataset = CachedDataset(self.cache_path)
            total = len(dataset)
            val_size = int(total * VAL_SPLIT)
            indices = torch.randperm(total).tolist()
            val_indices = indices[:val_size]
            train_indices = indices[val_size:]
            self.train_set = CachedDataset(self.cache_path, train_indices)
            self.val_set = CachedDataset(self.cache_path, val_indices)
        else:
            self.train_set = OnTheFlyDataset(self.nusc_map, self.lane_tokens, CACHE_SAMPLES)
            self.val_set = OnTheFlyDataset(
                self.nusc_map, self.lane_tokens, max(100, int(CACHE_SAMPLES * VAL_SPLIT))
            )

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_set,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_set,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=False,
        )


def train_model(nusc_map=None, lane_tokens=None, nusc=None):
    if DATA_MODE == "nuscenes" and ANCHOR_MODE != "map":
        if not os.path.exists(KMEANS_ANCHOR_PATH):
            print("kmeans anchors missing, generating...")
            if nusc is None:
                raise RuntimeError("nuscenes instance required to generate kmeans anchors")
            generate_kmeans_anchors(
                nusc, KMEANS_ANCHOR_PATH, clusters=KMEANS_K, max_iters=KMEANS_MAX_ITERS
            )

    model = DiffusionDriveLit()
    data_module = DiffusionDriveDataModule(nusc_map, lane_tokens, nusc=nusc)
    data_module.setup()

    if USE_CACHE:
        status = "rebuilt" if data_module.rebuilt_cache else "reused"
        print(
            f"cache enabled ({status}): {data_module.cache_path} | samples={CACHE_SAMPLES} | workers={NUM_WORKERS}"
        )
    else:
        print("cache disabled: using on-the-fly data generation")

    loggers = []
    if USE_TENSORBOARD:
        loggers.append(TensorBoardLogger(save_dir=TB_LOGDIR, name="run"))

    checkpoint_cb = ModelCheckpoint(
        dirpath=CKPT_DIR,
        filename=f"{CKPT_NAME}" + "-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    lr_cb = LearningRateMonitor(logging_interval="step")

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="gpu" if DEVICE.type == "cuda" else "cpu",
        devices=1,
        logger=loggers if loggers else True,
        callbacks=[checkpoint_cb, lr_cb],
        log_every_n_steps=LOG_EVERY,
        accumulate_grad_batches=ACCUMULATE_GRAD,
        gradient_clip_val=GRAD_CLIP,
        precision=PRECISION,
        detect_anomaly=ANOMALY_DETECT,
        enable_progress_bar=True,
    )

    ckpt_path = None
    if RESUME_PATH:
        if is_checkpoint_compatible(RESUME_PATH, model.model):
            ckpt_path = RESUME_PATH
        else:
            print("resume checkpoint incompatible, starting fresh")

    trainer.fit(model, datamodule=data_module, ckpt_path=ckpt_path)
    return model.model
