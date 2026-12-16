"""Fine-tunes one half of A2SB on pairs (input: a denoised clip, target: x). Run by a2sb.fit(), with A2SB's
environment, from its folder:  python a2sb_train.py run.json

A2SB (twosplit) is two networks of 566 M parameters, one for each half of the diffusion time (t in [0, 0.5] and
[0.5, 1]); each is fine-tuned on its own, from its released weights, with A2SB's loss (that of its training_step).
What is new is the data. A2SB learns to fill the bins above a cut from a clean clip that it cuts itself. Here, for
each segment of 3 s and a cut drawn between CUT_MIN and CUT_MAX times the cutoff fc of the clip's beam:
- the corrupted spectrogram (where the bridge starts) is the INPUT below the cut, noise above (as A2SB's mask);
- the clean one (where it ends) is the INPUT below the cut, x above.
So the band below the cut is the input's on both ends, as at inference (A2SB gives it back unchanged), and the network
learns to make up x's treble from what our denoiser leaves below the cut. The loss is on the bins above the cut only.
Validation: the same loss on fixed segments, cuts, times and noise (a curve that is not noise); the best checkpoint is
the one of lowest validation loss. At the end, the best network alone, in the format of the released checkpoints.
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path[0] = os.getcwd()  # A2SB's folder (its utils.py, datasets/...), not the folder of this file (our xdenoise/)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

SR = 44100
SEGMENT = 130560  # samples, as A2SB's training (256 STFT frames)


def instantiate(spec):
    import importlib
    module, name = spec["class_path"].rsplit(".", 1)
    return getattr(importlib.import_module(module), name)(**spec.get("init_args", {}))


def read_manifest(path):
    with open(path) as f:
        return [{"input": r["input"], "target": r["target"], "frames": int(r["frames"]), "fc": float(r["fc"])}
                for r in csv.DictReader(f)]


class Pairs(torch.utils.data.Dataset):
    """n segments: a pair drawn in proportion to its length, a start and a cut. `seed`: the same draw every time
    (validation), else random."""

    def __init__(self, rows, n, transforms, cut, seed=None):
        self.rows, self.n, self.transforms, self.cut, self.seed = rows, n, transforms, cut, seed
        self.w = np.array([r["frames"] for r in rows], dtype=float)
        self.w /= self.w.sum()

    def __len__(self):
        return self.n

    def read(self, path, start):
        y = sf.read(path, start=start, frames=SEGMENT, dtype="float32", always_2d=True)[0].mean(axis=1)
        return np.pad(y, (0, SEGMENT - len(y)))

    def __getitem__(self, i):
        from audio_transforms.transforms import apply_audio_transforms
        from corruption.corruptions import UpsampleMask

        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        for _ in range(20):  # not a silent segment
            r = self.rows[rng.choice(len(self.rows), p=self.w)]
            start = int(rng.integers(0, max(1, r["frames"] - SEGMENT)))
            x, y = self.read(r["target"], start), self.read(r["input"], start)
            if np.sqrt(np.mean(x ** 2)) > 1e-3:
                break
        peak = max(np.abs(x).max(), np.abs(y).max(), 1e-9)
        if peak > 1:  # same gain for both (A2SB's loader brings louder audio to 1)
            x, y = x / peak, y / peak
        X = apply_audio_transforms(torch.from_numpy(x), self.transforms)[0]
        Y = apply_audio_transforms(torch.from_numpy(y), self.transforms)[0]
        cutoff = int(rng.uniform(*self.cut) * r["fc"])
        mask = UpsampleMask.get_upsample_mask(Y, cutoff, cutoff, SR, dc_dropped=True)
        g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
        noise = torch.randn(Y.shape, generator=g) * 0.5  # fill_noise_level of A2SB
        return {"x_0_clean": Y * (1 - mask) + X * mask, "x_0_corrupted": Y * (1 - mask) + noise * mask, "loss_mask": mask}


def main(cfg):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    from A2SB_lightning_module import STFTBridgeModel

    class FineTuned(STFTBridgeModel):
        def loss(self, batch, t):
            x0, x1, mask = batch["x_0_clean"], batch["x_0_corrupted"], batch["loss_mask"]
            x_t = self.ddpm.q_sample(t, x0, x1, ot_ode=self.use_ot_ode)
            std = self.ddpm.get_std_fwd(t).view(-1, 1, 1, 1)
            out = self.vf_model(x_t, self.t_to_emb(t))
            return (((out - ((x_t - x0) / std).detach()) ** 2) * mask).sum() / mask.sum()

        def training_step(self, batch, batch_idx):  # A2SB's, without its print and grad norm of every step
            loss = self.loss(batch, self.sample_t_bounded(len(batch["loss_mask"])).to(self.device))
            self.log("train/loss", loss, on_step=True, on_epoch=False)
            return loss

        def validation_step(self, batch, batch_idx, dataloader_idx=0):
            with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                torch.manual_seed(batch_idx)  # the same times and noise at every validation
                n = len(batch["loss_mask"])
                t = self.train_t_min + (self.train_t_max - self.train_t_min) * (torch.arange(n, device=self.device) + 0.5) / n
                loss = self.loss(batch, t)
            self.log("val_loss", loss, on_epoch=True, batch_size=n, sync_dist=True)

        def on_validation_epoch_end(self):
            pass  # not A2SB's (sampling and plots)

    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(cfg["seed"], workers=True)
    a2sb_cfg = yaml.safe_load(Path("configs/ensemble_2split_sampling.yaml").read_text())["model"]
    transforms = [instantiate(t) for t in yaml.safe_load(Path("configs/inference_files_upsampling.yaml").read_text())["data"]["transforms_gt"]]
    t_min, t_max = cfg["t_range"]
    module = FineTuned(vf_model=instantiate(cfg.get("vf_model") or a2sb_cfg["vf_model"]), learning_rate=cfg["lr"], inv_transforms=[],
                       sampling_rate=SR, n_timestep_channels=a2sb_cfg["n_timestep_channels"], beta_max=a2sb_cfg["beta_max"],
                       use_ot_ode=a2sb_cfg["use_ot_ode"], train_t_min=t_min, train_t_max=t_max)

    resume = out / "last.ckpt"
    if not resume.exists():
        state = torch.load(cfg["init"], map_location="cpu", weights_only=False)["state_dict"]
        module.vf_model.load_state_dict({k.removeprefix("vf_model."): v for k, v in state.items() if k.startswith("vf_model.")})
        print("network from", cfg["init"], flush=True)

    micro = cfg["max_steps"] * cfg["accumulate"] * cfg["batch"]  # one long epoch: as many segments as the run needs
    loader = lambda ds, shuffle: torch.utils.data.DataLoader(ds, batch_size=cfg["batch"], shuffle=shuffle, drop_last=shuffle,  # noqa: E731
                                                             num_workers=cfg["num_workers"], persistent_workers=cfg["num_workers"] > 0)
    train = loader(Pairs(read_manifest(cfg["train_manifest"]), micro, transforms, cfg["cut"]), False)
    val = loader(Pairs(read_manifest(cfg["val_manifest"]), cfg["n_val"], transforms, cfg["cut"], seed=cfg["seed"]), False)

    best = ModelCheckpoint(dirpath=out, filename="best-{step}-{val_loss:.4f}", monitor="val_loss", mode="min", save_top_k=1,
                           save_last=True, every_n_train_steps=None)
    trainer = pl.Trainer(accelerator="auto", devices=1, precision=cfg["precision"], max_steps=cfg["max_steps"], max_epochs=-1,
                         accumulate_grad_batches=cfg["accumulate"], gradient_clip_val=0.5, gradient_clip_algorithm="norm",
                         val_check_interval=cfg["val_every"] * cfg["accumulate"], num_sanity_val_steps=0,
                         callbacks=[best], logger=CSVLogger(out), log_every_n_steps=cfg["log_every"],
                         enable_progress_bar=False, default_root_dir=out)
    if not resume.exists():  # the released network, for the curves
        pre = trainer.validate(module, val, verbose=False)[0]
        (out / "pre_valid.json").write_text(json.dumps(pre))
        print("released:", pre, flush=True)
    t = time.time()
    trainer.fit(module, train, val, ckpt_path=str(resume) if resume.exists() else None)
    trainer.save_checkpoint(resume)  # the end (ModelCheckpoint keeps last.ckpt at each validation only)
    print(f"training: {(time.time() - t) / 3600:.2f} h", flush=True)

    # the best network alone, as the released checkpoints (what A2SB's inference loads)
    path = best.best_model_path or str(resume)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    export = Path(cfg["export"])
    export.parent.mkdir(parents=True, exist_ok=True)
    tmp = export.with_suffix(".part")
    torch.save({"state_dict": {k: v for k, v in state.items() if k.startswith("vf_model.")}, "from": Path(path).name}, tmp)
    tmp.rename(export)
    print("best:", Path(path).name, "->", export, flush=True)


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
