"""Fine-tune Apollo (JusperLee/Apollo) on pairs: input = clip denoised by Mel-Band RoFormer, target = clean clip.

Run with the Python of Apollo's environment (xdenoise/apollo.py fit runs it):
    python paired_apollo.py fit run.json       # training, picks up from last.ckpt if there is one
    python paired_apollo.py predict pred.json  # restore WAV files with a checkpoint

The network, discriminator and losses are Apollo's (look2hear/), unchanged. What is new here:
- the data: pairs read from CSV manifests (input, target, gains, frames) instead of MUSDB + MP3 codec;
- mono: the discriminator gets 1 channel (Apollo's generator handles each channel on its own);
- start from the released generator; the discriminator is not released, so it starts from scratch, and the
  generator is trained on the spectral loss alone for `gan_warmup` updates while the discriminator catches up;
- optional gradient checkpointing of the 6 band-sequence layers (memory of a 3 s segment: ~12 GB -> ~3 GB);
- logging to CSV (Apollo's module logs to wandb).
Options of the run config (all off by default, so a config of 07_apollo_finetune runs as before):
- "select": "lsd_fc": the best checkpoint is the one of lowest LSD above the cutoff fc of the beam (the treble), with a
  guard on the band below fc (`guard_db`: SI-SDR below fc lower than the input's by more than this costs LSD), and never
  one of the warm-up (the generator has not met the discriminator yet). Needs an "fc" column in the manifests.
  Default: the best validation SI-SDR of the whole band (it grades the band below fc and picks warm-up checkpoints).
- "ema": decay of a moving average of the generator's weights (e.g. 0.999), validated and exported instead of them.
- "val_audio_every": every this many epochs, the first `val_audio` validation segments as WAV in val_audio/.
- "paqm_gamma": a perceptual term added to the generator's loss: PAQM of its output against the target
  (xdenoise/perceptual.py), weighing paqm_gamma times the rest of the loss (0: none).
- "visqol_gamma": the same with 5 - ViSQOL (xdenoise/visqol_torch.py: ViSQOL v3 audio mode in torch, differentiable).
- "select": "visqol": the best checkpoint is the one of highest ViSQOL (MOS-LQO, xdenoise/perceptual.py) on the first
  `n_visqol` validation segments (CPU, ~1.7 s per segment), never one of the warm-up. ViSQOL is also logged (not
  chosen by) with "visqol_gamma".
- "select": "paqm": the best checkpoint is the one of lowest PAQM's score (xdenoise/perceptual.py, on the GPU) on the
  validation segments, never one of the warm-up.
"""
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 44100
WINDOWS = [32, 64, 128, 256, 512, 1024, 2048]  # discriminator STFT windows, as in configs/apollo.yaml


def read_manifest(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({"input": r["input"], "target": r["target"], "input_gain": float(r["input_gain"]),
                         "target_gain": float(r["target_gain"]), "frames": int(r["frames"]),
                         "fc": float(r["fc"]) if r.get("fc") else 0.0})
    return rows


def read(path, start, n):
    x = sf.read(path, start=start, frames=n, dtype="float32", always_2d=True)[0].mean(axis=1)
    return np.pad(x, (0, n - len(x))) if len(x) < n else x


def segment_pair(r, start, n):
    """(target, input) of n samples from start, both [1, n], scaled together so that the larger peak is 1 (as Apollo's data)."""
    x = read(r["input"], start, n) * r["input_gain"]
    y = read(r["target"], start, n) * r["target_gain"]
    m = max(np.abs(x).max(), np.abs(y).max())
    if m > 0:
        x, y = x / m, y / m
    return torch.from_numpy(y.astype(np.float32))[None], torch.from_numpy(x.astype(np.float32))[None]


class TrainPairs(torch.utils.data.Dataset):
    """n random segments per epoch: a pair drawn in proportion to its length, then a random start (silent targets drawn again)."""

    def __init__(self, rows, seg, n):
        self.rows, self.seg, self.n = rows, seg, n
        self.w = [r["frames"] for r in rows]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        for _ in range(20):
            r = random.choices(self.rows, weights=self.w)[0]
            start = random.randint(0, max(0, r["frames"] - self.seg))
            y, x = segment_pair(r, start, self.seg)
            if y.abs().max() > 1e-3 and x.abs().max() > 1e-3:
                break
        return y, x


class ValPairs(torch.utils.data.Dataset):
    """n fixed segments (same draw every validation, so that the curve is not noise)."""

    def __init__(self, rows, seg, n, seed):
        rng = random.Random(seed)
        w = [r["frames"] for r in rows]
        self.items = []
        while len(self.items) < n:
            r = rng.choices(rows, weights=w)[0]
            start = rng.randint(0, max(0, r["frames"] - seg))
            if np.abs(read(r["target"], start, seg)).max() * r["target_gain"] > 1e-4:
                self.items.append((r, start))
        self.seg = seg

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        y, x = segment_pair(*self.items[i], self.seg)
        return y, x, torch.tensor(self.items[i][0]["fc"], dtype=torch.float32)  # fc 0: not in the manifest


def checkpoint_layers(generator):
    """Gradient checkpointing of each band-sequence layer: their activations are recomputed in the backward pass.
    Patches forward on the instances, so the state dict (and the released weights) keep their keys."""
    from torch.utils.checkpoint import checkpoint

    for block in generator.net:
        f = block.forward
        block.forward = lambda x, f=f: checkpoint(f, x, use_reentrant=False) if torch.is_grad_enabled() else f(x)


def generator_state(path, prefix="generator."):
    """Weights of Apollo's generator from: the released pytorch_model.bin, a best_model.pth of this script, or a Lightning
    checkpoint (`prefix`: "generator.", or "ema." for the moving average of its weights)."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    if any(k.startswith(prefix) for k in sd):
        sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    return sd


def band_grades(out, y, x, fc):
    """Per segment ([B, 1, T], fc [B] in Hz): LSD (dB) of out against y above fc, SI-SDR (dB) of out and of x against y
    below fc. The LSD compares power spectra (STFT 2048/512; y at the level of out; floor 80 dB under y's loudest bin)."""
    out, y, x = out[:, 0].float(), y[:, 0].float(), x[:, 0].float()
    f = torch.fft.rfftfreq(y.shape[-1], 1 / SR).to(y.device)
    low = lambda s: torch.fft.irfft(torch.fft.rfft(s) * (f[None] < fc[:, None]), n=s.shape[-1])  # noqa: E731

    def si_sdr(ref, est):
        a = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + 1e-12)
        return 10 * torch.log10(((a * ref).pow(2).sum(-1) + 1e-12) / ((est - a * ref).pow(2).sum(-1) + 1e-12))

    a = (out * y).sum(-1, keepdim=True) / (y.pow(2).sum(-1, keepdim=True) + 1e-12)
    w = torch.hann_window(2048, device=y.device)
    R, O = (10 * torch.log10(torch.stft(s, 2048, 512, window=w, return_complex=True).abs().pow(2) + 1e-20) for s in (a * y, out))
    floor = R.amax(dim=(1, 2), keepdim=True) - 80
    e = (torch.maximum(R, floor) - torch.maximum(O, floor)).pow(2).mean(-1)  # [B, bins]
    bins = torch.fft.rfftfreq(2048, 1 / SR).to(y.device)
    above = (bins[None] >= fc[:, None]).float()
    lsd = torch.sqrt((e * above).sum(-1) / above.sum(-1).clamp_min(1))
    yl = low(y)
    return lsd, si_sdr(yl, low(out)), si_sdr(yl, low(x))


def fit(cfg):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    from look2hear.discriminators.frequencydis import MultiFrequencyDiscriminator
    from look2hear.losses.gan_losses import MultiFrequencyDisLoss, MultiFrequencyGenLoss, freq_MAE
    from look2hear.losses.matrix import MultiSrcNegSDR
    from look2hear.models.apollo import Apollo

    class PairedApollo(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.generator = Apollo(**cfg["model"])
            self.discriminator = MultiFrequencyDiscriminator(1, WINDOWS)
            self.loss_g, self.loss_d = MultiFrequencyGenLoss(), MultiFrequencyDisLoss()
            self.neg_sisdr = MultiSrcNegSDR("sisdr")
            self.automatic_optimization = False  # two optimizers, as in Apollo's module
            self.ema = Apollo(**cfg["model"]).requires_grad_(False) if cfg.get("ema") else None  # not checkpointed: no grads
            if cfg["checkpointing"]:
                checkpoint_layers(self.generator)
            self.paqm = self.visqol = None
            if cfg.get("paqm_gamma") or cfg.get("visqol_gamma") or cfg.get("select") in ("paqm", "visqol"):
                import perceptual  # xdenoise/: PAQM, ViSQOL

                self.perceptual = perceptual
            if cfg.get("paqm_gamma"):
                self.paqm = perceptual.PaqmTerm(gamma=cfg["paqm_gamma"])
            if cfg.get("visqol_gamma"):
                self.visqol = perceptual.VisqolTerm(gamma=cfg["visqol_gamma"])
            if cfg.get("select") == "paqm":
                self.paqm_grade = perceptual.PaqmTerm()
            self.vq = []  # (target, output) of validation segments, for ViSQOL

        def updates_done(self):
            """Generator updates at the end of the current epoch (0 outside of fit: the validation before training)."""
            if self.trainer.state.fn != "fit":
                return 0
            return (self.current_epoch + 1) * (cfg["epoch_segments"] // (cfg["batch"] * cfg["devices"]))

        def training_step(self, batch, batch_idx):
            y, x = batch  # target, input
            opt_g, opt_d = self.optimizers()
            update = self.current_epoch * self.trainer.num_training_batches + batch_idx
            out = self.generator(x)

            # discriminator (least squares GAN)
            real, _ = self.discriminator(y)
            fake, _ = self.discriminator(out.detach())
            loss_d = self.loss_d(real, fake)
            opt_d.zero_grad()
            self.manual_backward(loss_d)
            self.clip_gradients(opt_d, gradient_clip_val=5, gradient_clip_algorithm="norm")
            opt_d.step()

            # generator: spectral loss alone during the warm-up, then Apollo's loss (spectral + adversarial + feature matching)
            mag = freq_MAE(out, y.unsqueeze(1))
            if update < cfg["gan_warmup"]:
                loss_g = mag
            else:
                fake, fmap_fake = self.discriminator(out)
                with torch.no_grad():
                    _, fmap_real = self.discriminator(y)
                loss_g = self.loss_g(fake, fmap_fake, fmap_real, out, y)
            logs = {}
            for name, term in (("paqm", self.paqm), ("visqol", self.visqol)):
                if term is not None:  # a perceptual term, scaled to weigh <name>_gamma times the rest
                    loss_g, p = term(loss_g, out.reshape(len(out), -1, out.shape[-1])[:, :1], y.reshape(len(y), -1, y.shape[-1])[:, :1])
                    logs[f"train/{name}"] = p.detach()  # PAQM's score, or 5 - ViSQOL (torch)
            opt_g.zero_grad()
            self.manual_backward(loss_g)
            finite = bool(torch.isfinite(loss_g)) and all(bool(torch.isfinite(p.grad).all()) for p in self.generator.parameters()
                                                          if p.grad is not None)
            if finite:
                self.clip_gradients(opt_g, gradient_clip_val=5, gradient_clip_algorithm="norm")
                opt_g.step()
            else:  # a NaN or an infinity in the gradients: this update is skipped, the weights stay finite
                opt_g.zero_grad()
                self.skipped = getattr(self, "skipped", 0) + 1
                print(f"[attention] update {update}: non-finite loss or gradients, skipped ({self.skipped} so far)", flush=True)
            if self.ema is not None:  # moving average of the generator's weights
                with torch.no_grad():
                    for pe, p in zip(self.ema.parameters(), self.generator.parameters()):
                        pe.lerp_(p, 1 - cfg["ema"])
                    for be, b in zip(self.ema.buffers(), self.generator.buffers()):
                        be.copy_(b)

            self.log_dict({"train/loss_g": loss_g, "train/loss_d": loss_d, "train/mag": mag, **logs}, on_step=True, on_epoch=False, prog_bar=True)

        def on_train_epoch_end(self):
            for s in self.lr_schedulers():
                s.step()

        def validation_step(self, batch, batch_idx):
            y, x, fc = batch
            out = (self.ema if self.ema is not None else self.generator)(x)
            loss = self.neg_sisdr(out, y)
            logs = {"val_loss": loss, "val_sisdr": -loss, "val_mag": freq_MAE(out, y.unsqueeze(1))}
            if bool((fc > 0).all()):
                lsd, low_out, low_in = band_grades(out, y, x, fc)
                logs |= {"val_lsd_fc": lsd.mean(), "val_sisdr_low": low_out.mean(), "val_low_gap": (low_out - low_in).mean()}
            if cfg.get("select") == "paqm":
                with torch.no_grad():
                    logs["val_paqm"] = self.paqm_grade.scores(out.reshape(len(out), -1, out.shape[-1])[:, :1],
                                                              y.reshape(len(y), -1, y.shape[-1])[:, :1]).mean()
            self.log_dict(logs, on_epoch=True, sync_dist=True, batch_size=len(y))
            grade_visqol = cfg.get("select") == "visqol" or cfg.get("visqol_gamma")
            if grade_visqol and (self.trainer.state.fn != "fit" or self.updates_done() > cfg["gan_warmup"]):
                for i in range(len(y)):  # graded at the end of the epoch (not during the warm-up: never chosen then)
                    if len(self.vq) < cfg.get("n_visqol", 64):
                        self.vq.append((y[i, 0].float().cpu().numpy(), out.reshape(len(out), -1, out.shape[-1])[i, 0].float().cpu().numpy()))
            every = cfg.get("val_audio_every", 0)
            if every and batch_idx == 0 and self.trainer.is_global_zero:
                fit_epoch = self.trainer.state.fn == "fit"
                if not fit_epoch or self.current_epoch % every == 0:
                    folder = Path(cfg["out"]) / "val_audio"
                    folder.mkdir(exist_ok=True)
                    tag = f"epoch_{self.current_epoch:03d}" if fit_epoch else "released"
                    for i in range(min(cfg.get("val_audio", 4), len(y))):
                        sf.write(folder / f"{tag}_{i}.wav", out[i, 0].float().cpu().numpy(), SR, subtype="FLOAT")
                        if not fit_epoch:  # once: what the segments are
                            sf.write(folder / f"input_{i}.wav", x[i, 0].float().cpu().numpy(), SR, subtype="FLOAT")
                            sf.write(folder / f"target_{i}.wav", y[i, 0].float().cpu().numpy(), SR, subtype="FLOAT")

        def on_validation_epoch_end(self):
            if cfg.get("select") == "visqol" or cfg.get("visqol_gamma"):  # -ViSQOL (lower is better)
                if self.vq:
                    v = float(np.nanmean([self.perceptual.visqol(r, o) for r, o in self.vq]))
                    self.vq = []
                    self.log("val_visqol", v, sync_dist=True)
                    score = torch.tensor(-v, device=self.device)
                else:
                    score = torch.tensor(1e6, device=self.device)  # the warm-up: never a checkpoint of it
                if cfg.get("select") == "visqol":  # the grade that picks the checkpoint
                    self.log("val_score", score, sync_dist=True)
            if cfg.get("select") == "paqm":  # the grade that picks the checkpoint (lower is better)
                score = self.trainer.callback_metrics["val_paqm"]
                if self.updates_done() <= cfg["gan_warmup"]:
                    score = torch.full_like(score, 1e6)  # never a checkpoint of the warm-up
                self.log("val_score", score, sync_dist=True)
            if cfg.get("select") == "lsd_fc":  # the grade that picks the checkpoint (lower is better)
                m = self.trainer.callback_metrics
                score = m["val_lsd_fc"] + 2 * torch.relu(-m["val_low_gap"] - cfg.get("guard_db", 0.5))
                if self.updates_done() <= cfg["gan_warmup"]:
                    score = torch.full_like(score, 1e6)  # never a checkpoint of the warm-up
                self.log("val_score", score, sync_dist=True)

        def configure_optimizers(self):
            opt_g = torch.optim.AdamW(self.generator.parameters(), lr=cfg["lr_g"], weight_decay=0.01)
            opt_d = torch.optim.AdamW(self.discriminator.parameters(), lr=cfg["lr_d"], weight_decay=0.01, betas=(0.5, 0.99))
            sched = [torch.optim.lr_scheduler.StepLR(o, step_size=2, gamma=0.98) for o in (opt_g, opt_d)]
            return [opt_g, opt_d], sched

    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(cfg["seed"], workers=True)
    seg = int(cfg["segment_seconds"] * SR)
    loader = lambda ds, shuffle: torch.utils.data.DataLoader(ds, batch_size=cfg["batch"], shuffle=shuffle, num_workers=cfg["num_workers"],
                                                             pin_memory=True, persistent_workers=cfg["num_workers"] > 0, drop_last=shuffle)
    train = loader(TrainPairs(read_manifest(cfg["train_manifest"]), seg, cfg["epoch_segments"]), True)
    val = loader(ValPairs(read_manifest(cfg["val_manifest"]), seg, cfg["n_val"], cfg["seed"]), False)

    if cfg.get("select") == "lsd_fc" and not all(r["fc"] > 0 for r in read_manifest(cfg["val_manifest"])):
        sys.exit(f"--select lsd_fc needs the cutoff fc of each clip: no fc column in {cfg['val_manifest']} "
                 "(run xdenoise.apollo_pairs again on the same folder: it writes the manifests again, with fc)")
    module = PairedApollo()
    resume = out / "last.ckpt"
    if cfg["init"] and not resume.exists():
        module.generator.load_state_dict(generator_state(cfg["init"]))
        print("generator from", cfg["init"], flush=True)
    if module.ema is not None and not resume.exists():
        module.ema.load_state_dict(module.generator.state_dict())

    monitor = "val_score" if cfg.get("select") in ("lsd_fc", "visqol", "paqm") else "val_loss"  # all: lower is better
    best_cb = ModelCheckpoint(dirpath=out, filename=f"best-{{epoch}}-{{{monitor}:.3f}}", monitor=monitor, mode="min",
                              save_top_k=1, save_last=True)
    trainer = pl.Trainer(accelerator="auto", devices=cfg["devices"], precision="32-true", max_epochs=cfg["max_epochs"],
                         strategy="ddp_find_unused_parameters_true" if cfg["devices"] > 1 else "auto",
                         callbacks=[best_cb, EarlyStopping(monitor, patience=cfg["patience"], mode="min")],
                         logger=CSVLogger(out), log_every_n_steps=cfg["log_every"], num_sanity_val_steps=0,
                         enable_progress_bar=False, default_root_dir=out)
    if not resume.exists():  # the starting point, for the curves
        pre = trainer.validate(module, val, verbose=False)[0]
        (out / "pre_valid.json").write_text(json.dumps(pre))
        print("before fine-tuning:", pre, flush=True)
    t = time.time()
    trainer.fit(module, train, val, ckpt_path=str(resume) if resume.exists() else None)
    print(f"training: {(time.time() - t) / 3600:.2f} h", flush=True)

    if trainer.is_global_zero:  # the best generator alone, in the format of Apollo's inference.py (--checkpoint)
        best = best_cb.best_model_path or str(sorted(out.glob("best-*.ckpt"))[-1])
        prefix = "ema." if cfg.get("ema") else "generator."
        torch.save({"model_name": "Apollo", "state_dict": generator_state(best, prefix), "model_args": cfg["model"],
                    "from": Path(best).name, "weights": prefix[:-1]}, out / "best_model.pth")
        print("best:", Path(best).name, "->", out / "best_model.pth", flush=True)


def predict(cfg):
    from inference import run_model  # Apollo's chunked overlap-add
    from look2hear.models.apollo import Apollo

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Apollo(**cfg["model"])
    model.load_state_dict(generator_state(cfg["checkpoint"]))
    model.to(device).eval()
    chunk, overlap, pad = (int(s * SR) for s in (cfg["chunk_seconds"], 1.0, 1.0))
    t = time.time()
    for f in cfg["files"]:
        x = sf.read(f["in"], dtype="float32", always_2d=True)[0].mean(axis=1)
        with torch.inference_mode():
            y = run_model(model, torch.from_numpy(x)[None, None], device, chunk_samples=chunk, overlap_samples=overlap, chunk_pad_samples=pad)
        Path(f["out"]).parent.mkdir(parents=True, exist_ok=True)
        sf.write(f["out"], y[0, 0].numpy(), SR, subtype="FLOAT")
    print(f"{len(cfg['files'])} files in {time.time() - t:.0f} s on {device}", flush=True)


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    cfg = json.loads(Path(path).read_text())
    sys.path.insert(0, cfg["apollo_dir"])  # look2hear/ and inference.py
    {"fit": fit, "predict": predict}[cmd](cfg)
