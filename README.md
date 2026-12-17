# Denoising and bandwidth extension of audio signals recovered from magnetic tape using X-rays

EPFL CS-433 Machine Learning, Project 2 (ML for Science, with the Paul Scherrer Institute).
Team: Timael Andrié, Paul Begel, Noa Floret.

An X-ray beam reads a magnetic tape without playing it. What comes out is `x' = h * x + n`: the sound `x` blurred by the
beam `h` (a low-pass filter, -3 dB at about 3.8 kHz and -30 dB at 20 kHz) plus white and pink noise `n`. We restore `x` in two steps:

1. **Denoising**: Mel-Band RoFormer fine-tuned from aufr33's denoiser (`ft1`: target `h * x`; `ft2`: target `x`).
2. **Bandwidth extension**: Apollo fine-tuned on pairs `(h * x, x)` (`apollo_hx`). The final model is `ft1 -> apollo_hx`.

**Start with [`main.ipynb`](main.ipynb)**: it goes through the report (model, data, tables, figures, listening examples) and
lets one listen to every model on an example.

**Listening to the examples.** GitHub does not show the audio players of a notebook. To listen, either download the repository and open the main notebook (the clips are in `results/examples/`), or watch the video: we uploaded a YouTube video containing a sample going through each model we built: https://www.youtube.com/watch?v=25vZbSbkmFw

## What is, and is not, in this repository

| | In the repository | Not in the repository |
|---|---|---|
| Code | metrics, beam model, inference, training and evaluation of both steps, slurm scripts | TEP, the Tape Emulation Pipeline of the PSI (confidential) |
| Data | 1 test clip of our own music, UNAGI (noisy, `h * x`, clean, and the output of each model) | the clean and noisy clips and the (clean, noisy) pairs: the licenses of the sources and TEP's restrictions forbid sharing them; they are in a private Hugging Face repo that we cannot open |
| Results | every number and figure of the report: `results/` (`scripts/report_numbers.py` recomputes every number) | real readouts of tapes (NDA with the PSI) |
| Pre-trained models | `weights/manifest.json` only (their list and checksums) | all our fine-tuned models are on our public [Hugging Face repo of weights](https://huggingface.co/epfl-xray-tape-ml-p2/xray-tape-denoising-models): `python -m xdenoise.download_weights` (final pipeline: `ft1`, `ft2`, `apollo_hx`), `--all` for the others (Apollo ft1, ft2, ViSQOL variants, A2SB fine-tuned; about 11 GB) |

**The pairs come from TEP.** We degrade clean music with the TEP, which models the readout (beam + shot noise + pink noise),
with the noise level of a real readout (see "Measurement model" below). The code here starts from the output of TEP
(see "Data format"); anyone who can make `(noisy, h * x, x)` triplets can retrain and re-evaluate everything.
The grades of `results/` were computed on 500 held-out test clips, grouped by track (no track is in both train and test).

## Layout

```
main.ipynb               the main notebook with the listening examples
xdenoise/
  beam.py                the beam h (skewed Gaussian), its cutoff fc and attenuation
  metrics.py             SI-SDR (whole band and bands relative to fc), treble balance, LSD, coherence, level
  melband.py             step 1: loads aufr33 / ft1 / ft2 (ZFTurbo's code, fetched at a fixed commit), chunked denoising
  apollo.py              step 2: loads Apollo (fetched at a fixed commit), restoration, fine-tuning
  restore.py             both steps in one command
  evaluate.py            grades the models on a folder of test clips
  fetch_hf_audio.py, prepare_audio.py   data preparation: download MUSDB18-HQ, cut the music into 10 s clean clips (+ `group`)
  pairs.py, apollo_pairs.py   make the training pairs of each step from TEP's output
  paired_apollo.py       Apollo fine-tuning on pairs (our training loop)
  a2sb.py, a2sb_driver.py, a2sb_train.py   A2SB (tried, not retained): setup, prediction, fine-tuning
  stems.py               source separation (BS-RoFormer SW) before step 2, restoration stem by stem (tried, not retained)
  blend.py               the noisy signal put back around fc on top of a denoiser (tried, not retained)
  perceptual.py, visqol_torch.py, msst_perceptual.py   perceptual loss (ViSQOL) and model selection (PAQM) (tried, not retained)
  download_weights.py    downloads ft1, ft2, apollo_hx (and with --all the other models) from Hugging Face, SHA-256 checked, see weights/manifest.json
scripts/export_weights.py    makes ft1.pt, ft2.pt from the training checkpoints (for us, to upload them)
scripts/report_numbers.py    recomputes every number of the report from results/ and compares it to the printed value (writes results/report_numbers.csv)
slurm/                   the cluster jobs (EPFL Kuma, 1 GPU) that trained the models: see below
results/                 stage1/ (Table I), stage2/ (Table II), step1/ (train vs test), examples/ (audio)
weights/                 manifest.json (the weights themselves are on Hugging Face)
```

## Data format

All audio is WAV, mono, 44.1 kHz. Everything here starts from the output of TEP: for each clip, `noisy` (x'), `hx` (h * x, the target of
`ft1`), `x` (the clean clip as the simulator reads it, aligned with the others; the target of `ft2` and Apollo), `fc` (Hz), `group`
(clips of one track, which stay in one split) and optionally `x_gain`.
The scripts read them from an `index.jsonl` (one row per clip): its fields are described at the top of `xdenoise/pairs.py` (training) and `xdenoise/evaluate.py` (grades).

**The clips are not shared.** The clean clips and the noisy `random_readout` clips (with their `metadata.jsonl`) are in a private Hugging Face repo: the licenses of the sources (MedleyDB, MUSDB18-HQ, MusicNet, RWC) do not allow redistribution, UNAGI is private, and the noisy clips come from TEP (PSI, under disclosure restrictions). We cannot give access to it; only the weights have a second, public repo.

**Where `hx` and `x` come from.** Our private Hugging Face dataset holds the clean clips and the noisy clips of the `random_readout` production (with
`metadata.jsonl`: the beam size, angle, speed and skew of each clip). It holds no `hx`: `hx` is computed, and it exists only on EPFL's cluster
(Kuma), in the scratch folder of the pairs. When the pairs are made (`pairs` step, first job of the training scripts), `hx` is the clean clip
through the beam stage of TEP alone, with the noises off and the beam settings of that clip (`beam_only` of TEP): redoing it needs TEP.
`x` is the clean clip as the simulator reads it: read at the positions `k (n-1)/n` for a clip of `n` samples (a resampling from `n-1` to `n`
samples), so that it is aligned with `hx`; `x_gain` is the factor that gives `hx` back from `x` through the beam.

## Datasets

Clean music cut in 10 s segments (the segments of one track are one `group`, never in train and test). Licenses forbid redistribution of most of them.

| Dataset | Clips | Hours | License | Cite |
|---|---:|---:|---|---|
| [MedleyDB 1.0](https://zenodo.org/records/1649325) | 2 543 | 7.1 | CC BY-NC-SA 4.0 | Bittner et al., ISMIR 2014 |
| [MUSDB18-HQ](https://doi.org/10.5281/zenodo.3338373) | 2 560 | 7.1 | academic use only | Rafii et al., 2019 |
| [MusicNet](https://zenodo.org/records/5120004) | 9 943 | 27.6 | CC BY 4.0 | Thickstun et al., ICLR 2017 |
| [RWC](https://zenodo.org/records/17177919) (G, J, P, R) | 6 328 | 17.6 | CC BY-NC 4.0 | Goto et al., ISMIR 2002 and 2003 |
| UNAGI (our own music) | 2 098 | 5.8 | private | - |

Total 23 472 clips, 65.2 h. UNAGI is private; the example clip of this repository is one of our tracks, shared with our agreement.

## Results files

`results/stage1/results.csv` (step 1, 500 test clips x 10 methods) and `results/stage2/results.csv` (step 2, 500 clips x 8 methods) come from the
cluster, with the code of our working project (it needs TEP's pairs and a GPU). The 500 test clips are 100 per dataset, tracks never trained on,
graded against the clean clip `x` (simulated data, not real readouts). `results/stage2/apollo_hxinit_results.csv` adds more Apollo variants (14 methods),
`noisy_lsd.csv` the LSD of the noisy input, `step1/` the evaluation of step 1 on train/valid/test tracks. `main.ipynb` explains the columns.
We uploaded a YouTube video containing a sample going through each model we built : https://www.youtube.com/watch?v=25vZbSbkmFw.


## Reproduce

Python 3.12. We ran with torch 2.14.1 (CUDA 12.6); the other versions are in `requirements.txt`.

[uv](https://docs.astral.sh/uv/) installs the environment. `requirements.in` lists the direct dependencies; `requirements.txt` is the locked
list that `uv pip compile` made from it (the command is in its first lines). torch is not in it, as its build depends on the machine.
`requirements-train.txt` is the same for the fine-tuning (`requirements.in` + `requirements-train.in`).

```bash
uv venv --python 3.12 && . .venv/bin/activate
uv pip install torch torchaudio --torch-backend=auto     # the build that matches the machine (cu126 on Kuma; --torch-backend=cpu without GPU)
uv pip install -r requirements.txt                       # the locked versions
jupyter lab main.ipynb                                   # the report, with the listening examples, in a few minutes on a laptop CPU
python scripts/report_numbers.py                         # every number of the report recomputed from results/ (a few seconds)
```

**1. Restore a clip** (one GPU; a 10 s clip takes about 200 s on 2 CPU cores for step 1 alone).
```bash
python -m xdenoise.download_weights                    # ft1, ft2, apollo_hx from our public Hugging Face repo of weights
python -m xdenoise.restore noisy.wav restored.wav      # ft1 -> apollo_hx. --denoiser ft2|aufr33, --apollo none
```
The first call also fetches, at fixed commits, ZFTurbo's MSST code (`a939b38`), aufr33's denoiser weights (MSST release v.1.0.7)
and the code of Apollo (`e84bcac`) into `third_party/` and `weights/`.

**2. Grade** on test clips ("Data format" below):
```bash
python -m xdenoise.evaluate --clips <clips> --out <out> --denoisers aufr33 ft1 ft2 --apollo hx=weights/apollo_hx/best_model.pth released=released
```

**Data preparation** (the clean clips; the noisy clips then come from TEP, which is not shared):
```bash
python -m xdenoise.fetch_hf_audio danjacobellis/musdb18HQ --out <tracks> --where instrument=mixture --name folder   # MUSDB18-HQ only
python -m xdenoise.prepare_audio <tracks> --out <clips> --seconds 10        # mono, 10 s segments, segments.jsonl (group of each)
```

**3. Train** (needs TEP's triplets and a cluster; the scripts are the ones we ran, `#SBATCH` lines are for EPFL's Kuma):
```bash
bash slurm/setup.sh                                          # once, on the login node
sbatch slurm/pairs.sbatch                                    # pairs of step 1 (targets h*x and x)
sbatch slurm/train_melband.sbatch                            # ft1, ft2 (about 12 h on one GPU)
sbatch slurm/apollo_pairs.sbatch; sbatch slurm/train_apollo.sbatch   # step 2
sbatch --export=ALL,PERC=visqol slurm/train_perceptual.sbatch                         # ViSQOL loss with PERC=visqol, PAQM selection (tried, not retained: not in the report's tables)
sbatch --export=ALL,SPLIT=0.0_0.5 slurm/train_a2sb.sbatch     # A2SB fine-tuned (tried, not retained); WITH_VARIANTS=1 bash slurm/setup.sh fetches it and BS-RoFormer SW
```
Splits are made by track (`group`): the segments of one track are never in different sets. The seeds are in the scripts.

## What we tested here

`xdenoise.metrics` and `xdenoise.beam` reproduce the stored grades of `results/`. The last section of `main.ipynb` runs `ft1` and `apollo_hx` again on the example and scores them against the stored clips. `blend.py` was run on the example. `ft1`, `ft2`, the training scripts, `xdenoise.pairs`, `a2sb.py` and `stems.py` (adapted from the project's working repository, compiled but not re-run here) need TEP's data and a GPU cluster and were not re-run from this layout: they are the code that
trained the models, moved and cleaned up.

## Sources and citations

- Mel-Band RoFormer: Wang et al. 2023 (arXiv 2310.01809); training and inference code: [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training), commit `a939b38`; aufr33's denoiser weights (MSST release v.1.0.7).
- Apollo: Li et al., ICASSP 2025, [JusperLee/Apollo](https://github.com/JusperLee/Apollo), commit `e84bcac`, released weights on Hugging Face.
- A2SB (NVIDIA, tried, not in the final model): Kong et al. 2025, [NVIDIA/diffusion-audio-restoration](https://github.com/NVIDIA/diffusion-audio-restoration), commit `02ddff0` (code and weights: NVIDIA license, non-commercial research only).
- BS-RoFormer SW (jarredou; source separation, tried, not in the final model): ZFTurbo's MSST implementation, weights from the Hugging Face mirror `enerjazzer/BS-ROFO-SW-Fixed`.
- Datasets (licenses in the table "Datasets" above):
  - MedleyDB 1.0: R. M. Bittner, J. Salamon, M. Tierney, M. Mauch, C. Cannam, J. P. Bello, "MedleyDB: A Multitrack Dataset for Annotation-Intensive MIR Research", ISMIR 2014, pp. 155-160. Data: [doi:10.5281/zenodo.1649325](https://zenodo.org/records/1649325).
  - MUSDB18-HQ: Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis, R. Bittner, "MUSDB18-HQ - an uncompressed version of MUSDB18", Zenodo, 2019, [doi:10.5281/zenodo.3338373](https://doi.org/10.5281/zenodo.3338373).
  - MusicNet: J. Thickstun, Z. Harchaoui, S. M. Kakade, "Learning Features of Music from Scratch", ICLR 2017 (arXiv 1611.09827). Data: [zenodo.org/records/5120004](https://zenodo.org/records/5120004).
  - RWC Music Database: M. Goto, H. Hashiguchi, T. Nishimura, R. Oka, "RWC Music Database: Popular, Classical and Jazz Music Databases", ISMIR 2002, pp. 287-288, and "RWC Music Database: Music Genre Database and Musical Instrument Sound Database", ISMIR 2003, pp. 229-230. Data: [zenodo.org/records/17177919](https://zenodo.org/records/17177919).
  - UNAGI: our own music, private.
- ViSQOL (`visqol-python`, and our torch version) as a loss and PAQM (`torchpaqm`) to choose the checkpoints, in the perceptual-loss experiments.

## Use of AI

We used AI assistants (Claude) for cleaning up code and documentation. See the report appendix.
