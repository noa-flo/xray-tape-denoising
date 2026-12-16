"""Runs A2SB's ensembled_inference.py with a cut per file. Run by a2sb.predict(), with A2SB's environment, from its folder.

Its config gives one cut (upsample_mask_kwargs) to all the files of a run, and each run loads its 4.6 GB of weights.
Here each file gets its own cut, read from the JSON file named by $A2SB_CUTOFFS ({output_subdir: Hz}): the prediction
dataset notes the file it loads, and the mask of the cut uses that file's cut. Its prediction loader has no workers
(num_workers=0), so both happen in this process.

Start from an estimate: with $A2SB_INIT (JSON {output_subdir: WAV of a first estimate of the clean clip,
same length and scale as the input}) and $A2SB_T0 (t0 in (0, 1]), the diffusion does not start from the corrupted clip
at t = 1 (noise above the cut) but at t0, from a sample of the bridge between the estimate (as x_0) and the corrupted
clip (as x_1), as in SDEdit: x_t0 = q(x_t0 | x_0 = estimate above the cut, input below, x_1). It then runs from t0 down
to the end of A2SB's schedule (0.05) with as many steps as the full schedule gives to that stretch. t0 near 0 keeps the
estimate; t0 = 1 is A2SB as usual.
"""

import json
import os
import runpy
import sys

sys.path[0] = os.getcwd()  # A2SB's folder (its utils.py, datasets/...), not the folder of this file (our xdenoise/)

import corruption.corruptions as corruptions  # noqa: E402  (A2SB's modules)
import datasets.datasets as datasets  # noqa: E402

CUTOFFS = json.load(open(os.environ["A2SB_CUTOFFS"]))
INIT = json.load(open(os.environ["A2SB_INIT"])) if os.environ.get("A2SB_INIT") else None
T0 = float(os.environ.get("A2SB_T0", "1"))
current = {}

get_item = datasets.FullSequencePredictDataset.__getitem__


def __getitem__(self, index):
    name = self.audio_file_list[index]["output_subdir"]
    current["cutoff"] = CUTOFFS[name]
    item = get_item(self, index)
    if INIT is not None:
        import librosa
        import torch
        from audio_transforms.transforms import apply_audio_transforms

        audio, _ = librosa.load(INIT[name], sr=self.sampling_rate)
        init, _ = apply_audio_transforms(torch.from_numpy(audio), self.transforms_gt)
        w = item["x_0_clean"].shape[-1]
        init = init[..., :w]
        if init.shape[-1] < w:  # a few frames short: the input's own frames there
            init = torch.cat([init, item["x_0_clean"][..., init.shape[-1]:]], dim=-1)
        item["x_0_init"] = init
    return item


def __call__(self, spec):
    c = current["cutoff"]
    return self.get_upsample_mask(spec, c, c, self.sampling_rate, self.dc_dropped)


datasets.FullSequencePredictDataset.__getitem__ = __getitem__
corruptions.UpsampleMask.__call__ = __call__

if INIT is not None:
    import torch
    from scipy.io.wavfile import write as write_wav

    import A2SB_lightning_module as lm
    from diffusion import get_multidiffusion_vf, multidiffusion_pad_inputs, multidiffusion_unpad_outputs

    @torch.no_grad()
    def sample_from(self, x_1, x_start, t_steps, mask, win_length, hop_length, batch_size):
        """ddpm_sample of A2SB (mask_pred_x0, multidiffusion), started from x_start at t_steps[0] instead of x_1 at 1."""
        width = x_1.shape[-1]
        x_1 = multidiffusion_pad_inputs(x_1, win_length, hop_length)
        mask = multidiffusion_pad_inputs(mask, win_length, hop_length)
        x_t = multidiffusion_pad_inputs(x_start, win_length, hop_length)
        pred_x0 = None
        for i in range(t_steps.shape[1] - 1):
            t, t_prev = t_steps[:, i], t_steps[:, i + 1]
            t_emb = self.t_to_emb(t).repeat(x_1.shape[0], 1)
            vf = get_multidiffusion_vf(self.get_vf_model(t[0].item()), x_t, t_emb, win_length=win_length,
                                       hop_length=hop_length, batch_size=batch_size)
            pred_x0 = self.ddpm.get_pred_x0(t, x_t, vf)
            pred_x0 = pred_x0 * mask + (1 - mask) * x_1
            x_t = self.ddpm.p_posterior(t_prev, t, x_t, pred_x0, ot_ode=self.use_ot_ode)
            xt_true = x_1
            if not self.use_ot_ode:
                xt_true = xt_true + self.ddpm.get_std_t(t_prev) * torch.randn_like(xt_true)
            x_t = (1. - mask) * xt_true + mask * x_t
        return multidiffusion_unpad_outputs(pred_x0, width)

    @torch.no_grad()
    def predict_step(self, batch, batch_idx):
        assert batch["x_0_clean"].shape[0] == 1
        out_dir = os.path.join(self.predict_output_dir, batch["outdir"][0])
        os.makedirs(out_dir, exist_ok=True)
        x_1, mask, init = batch["x_0_corrupted"], batch["loss_mask"], batch["x_0_init"].to(batch["x_0_corrupted"])
        end = 0.05  # the end of A2SB's schedule (torch.linspace(1, 0.05, predict_n_steps))
        n = max(2, int(round(int(self.predict_n_steps) * (T0 - end) / (1 - end))) + 1)
        t_steps = torch.linspace(T0, end, n).unsqueeze(0).to(x_1.device)
        x0 = mask * init + (1 - mask) * x_1  # the estimate above the cut, the input below (kept as it is anyway)
        x_start = self.ddpm.q_sample(t_steps[:, 0], x0, x_1, ot_ode=self.use_ot_ode)  # below the cut: x_1 + noise, as A2SB
        out = sample_from(self, x_1, x_start, t_steps, mask, self.predict_win_length, self.predict_hop_length,
                          self.predict_batch_size)
        write_wav(os.path.join(out_dir, "recon.wav"), batch["output_sr"], self.vocode_stft(out.cpu())[0].cpu().data.numpy())
        write_wav(os.path.join(out_dir, "dirty.wav"), batch["output_sr"], self.vocode_stft(x_1.cpu())[0].cpu().data.numpy())

    lm.TimePartitionedPretrainedSTFTBridgeModel.predict_step = predict_step

sys.argv[0] = "ensembled_inference.py"
runpy.run_path("ensembled_inference.py", run_name="__main__")
