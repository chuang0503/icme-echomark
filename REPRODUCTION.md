# ReEcho Reproduction

This file marks the latest working source snapshot and records the manual setup
needed after this repo is synced to GitHub. The repository should contain code,
manifests, and documentation; large datasets, checkpoints, logs, notebooks, and
generated reports are intentionally local artifacts.

## Working Code Marker

Current marker:

- Branch: `master`
- Base commit before this reproduction note: `81612dcb6c3d717093b618e9696798780bfdaab7`
- Recommended active code path: `AAAI_code/12_bit_exp`
- Recommended training entry point: `AAAI_code/12_bit_exp/train_ddp.py`

At the time this file was created, the working tree had important uncommitted
source changes:

- `.gitignore`
- `AAAI_code/12_bit_exp/`
- `AAAI_code/12_bit_poly_distortion/`
- `AAAI_code/deprecated/`
- `REPRODUCTION.md`

Before pushing to GitHub, make an explicit source snapshot:

```bash
git status --short --untracked-files=all
git add .gitignore REPRODUCTION.md
git add AAAI_code/12_bit_exp AAAI_code/12_bit_poly_distortion
git add AAAI_code/deprecated
git commit -m "Mark latest working ReEcho reproduction code"
git tag -a reecho-working-2026-06-03 -m "Latest working ReEcho reproduction snapshot"
```

If the deprecated experiments should not be preserved in GitHub, omit
`AAAI_code/deprecated` from the `git add` command. Do not force-add ignored
datasets or checkpoints unless they are deliberately being moved to Git LFS or
another artifact store.

## What GitHub Will Not Contain

The `.gitignore` excludes generated and heavy files, including:

- `data/` directories at any depth, except files that were already tracked
- `checkpoints/`, `save/`, `wav_example/`, `experiment/`, `figure/`
- `*.pth`, `*.pt`, `*.ckpt`, `*.safetensors`
- `*.tar.gz`, `*.tgz`, `*.zip`
- `*.npy`, `*.npz`, `*.mat`
- `*.log`, `*.ipynb`, `*_report.html`

Local artifact sizes observed in this workspace:

- `AAAI_code/data`: about 47 GB
- root `checkpoints`: about 2 GB
- `AAAI_code/12_bit_exp/checkpoints`: about 16 GB
- `AAAI_code/12_bit_poly_distortion/checkpoints`: about 512 MB

These files must be reconstructed, downloaded, or copied locally after clone.

## Code Layout

Use `AAAI_code/12_bit_exp` for the current reproduction target. It contains the
latest EchoMarkNet implementation and a DDP script that wraps the model through
a proper `forward` path.

Other useful paths:

- `AAAI_code/12_bit_poly_distortion`: older 12-bit separator/generator/watermark
  training path with distortion/noise support.
- `AAAI_code/EchoMark`: older tracked EchoMark code.
- `ReEcho_Net`: older ReEcho network code.
- `AAAI_code/deprecated`: archived experiments kept only for provenance.

## Environment

The checked-in `requirements.txt` is a captured local environment. It includes
some Conda `file://` references and nightly CUDA PyTorch packages, so a fresh
machine may need a human or LLM agent to clean the file or install equivalent
packages manually.

Recommended setup:

```bash
conda create -n reecho python=3.12
conda activate reecho
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If that fails on the `file://` or nightly PyTorch entries, install a compatible
CUDA build of `torch` and `torchaudio` first, then install the remaining core
packages:

```bash
python -m pip install torch torchaudio
python -m pip install numpy scipy librosa soundfile matplotlib tqdm icecream scikit-learn acoustics speechbrain
```

Training expects CUDA GPUs. DDP uses the NCCL backend and will not run as-is on
CPU-only machines.

## Dataset Preparation

The current active data loader is `AAAI_code/12_bit_exp/new_dataloader.py`.
It expects the dataset root to contain LibriSpeech, RIRS_NOISES, BUT ReverbDB,
and three manifest files:

```text
AAAI_code/data/
  LibriSpeech/
    train-clean-100/
    dev-clean/
    test-clean/
  RIRS_NOISES/
    real_rirs_isotropic_noises/
    pointsource_noises/
  BUT_ReverbDB/
  BUT_RIR_list.txt
  rir_list_corrected
  noise_list
```

The tracked manifests are:

- `AAAI_code/data/BUT_RIR_list.txt`
- `AAAI_code/data/rir_list_corrected`
- `AAAI_code/data/noise_list`

The actual audio archives and extracted audio folders are ignored by Git and
must be prepared manually.

Human/manual steps:

1. Accept dataset licenses and download the required LibriSpeech subsets:
   `train-clean-100`, `dev-clean`, and `test-clean`.
2. Download/extract RIRS_NOISES so the paths in `rir_list_corrected` and
   `noise_list` resolve under `AAAI_code/data/RIRS_NOISES`.
3. Download/extract BUT ReverbDB RIR-only data so `BUT_RIR_list.txt` resolves
   under `AAAI_code/data/BUT_ReverbDB`.
4. Keep archives and extracted data local; do not commit them to normal Git.

LLM-agent-safe setup steps:

1. Patch hardcoded dataset roots before running if the clone path differs.
   For `AAAI_code/12_bit_exp/new_dataloader.py`, replace the absolute
   `ROOT_PATH` with a repo-relative path:

   ```python
   ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
   ```

2. Apply the same patch to `AAAI_code/12_bit_poly_distortion/new_dataloader.py`
   if reproducing that older experiment.
3. If a manifest path is broken, update the manifest instead of moving dataset
   folders into source directories.
4. Reduce `num_workers`, `batch_size`, or both when running on a smaller machine.

Dataset smoke test:

```bash
cd AAAI_code/12_bit_exp
python new_dataloader.py
```

Expected behavior: it prints dataset lengths for LibriSpeech, RIRS, BUT, and
noise, then prints one batch shape. If it fails, fix dataset paths before
starting training.

## Checkpoints

Checkpoints are ignored. The training scripts accept an optional
`--checkpoint <path>` CLI argument to resume from a local file. Omit it to
train from scratch. If the path is given but missing, training errors out.

Generated checkpoints are written to `checkpoints/<MMDD_HHMM>/` relative to the
directory where the script is launched. For predictable paths, run training from
inside the experiment directory.

## Training Commands

Recommended DDP run:

```bash
cd AAAI_code/12_bit_exp
torchrun --standalone --nproc_per_node=NUM_GPUS train_ddp.py
```

Single-GPU/debug run:

```bash
cd AAAI_code/12_bit_exp
python train.py
```

Older 12-bit poly/distortion path:

```bash
cd AAAI_code/12_bit_poly_distortion
torchrun --standalone --nproc_per_node=NUM_GPUS train_ddp.py
```

The default scripts use long runs, high worker counts, and GPU-sized batches.
For a quick verification run, edit the script temporarily to lower `epochs`,
`batch_size`, and `num_workers`.

## Human Or LLM Agent Checklist

Before training:

- Confirm the intended Git commit/tag is checked out.
- Confirm ignored data and checkpoint artifacts are restored locally.
- Patch hardcoded `ROOT_PATH` values for the current clone.
- Run the dataloader smoke test.
- Confirm CUDA, PyTorch, and Torchaudio versions are compatible.

During training:

- Record the command, GPU count, batch size, worker count, checkpoint path, and
  dataset root.
- Save `training.log` outside Git or in an artifact store.
- Preserve the best checkpoint outside Git.

After training:

- Record validation metrics printed by the script.
- Store checkpoints and logs in an external artifact location.
- Do not commit generated `.pth`, `.log`, `.ipynb`, report HTML, or dataset
  files unless the project intentionally changes artifact policy.
