# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

This repo reproduces the **EchoMark** paper for presentation. The goals are:

1. **Audio examples** — generate clean listening demos that showcase watermark transparency and robustness.
2. **Supplementary details** — run targeted ablations or observations (e.g. varying `msg_len`, noise SNR, RIR type) to fill gaps not covered in the paper.
3. **Minor improvements** — small code-quality or usability fixes are fine if they make reproduction easier.

**Scope constraint:** do not redesign the model, add new tasks, or extend beyond what the paper defines. The architecture and training setup are fixed; the job here is to make them run cleanly and produce presentable outputs.

## Active Code

Use `train/` as the active directory. `train-backup/` is an archived snapshot — do not modify it.

## Paths and Checkpoints

- **Dataset root** — passed once via `--data-root` to `prepare_manifests.py`. Resulting JSONL manifests live in `train/data/` (gitignored). The training scripts only need `--data-dir`, not the raw dataset root.
- **Resume checkpoint** — `train/train.py` and `train/train_ddp.py` accept an optional `--checkpoint <path>`. Omit it to train from scratch. If the path is given but missing, training errors out (no silent fallback).

## Environment

Conda environment: **echomark** (Python 3.12, PyTorch 2.11, CUDA 12.9, RTX 5090)

Always run code with:
```bash
conda run -n echomark python <script>
# or activate first: conda activate echomark
```

To recreate from scratch:
```bash
conda create -n echomark python=3.12 -y
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
```

## Commands

```bash
# 1. Build lhotse manifests once per machine (writes to train/data/)
python train/prepare_manifests.py --data-root /path/to/datasets --output-dir train/data

# 2. Dataloader smoke test
python train/lhotse_dataloader.py --data-dir train/data --data-root /path/to/datasets --split train

# 3. Single-GPU training
python train/train.py --data-dir train/data [--checkpoint <path>]

# Multi-GPU DDP training
torchrun --standalone --nproc_per_node=NUM_GPUS train/train_ddp.py --data-dir train/data [--checkpoint <path>]
```

## Architecture

**EchoMark** embeds a binary watermark into a Room Impulse Response (RIR), then detects the watermark from the resulting reverberant speech. The pipeline runs in two explicit steps:

1. **`rir_step(wav, msg)`** — encodes the watermark into a modified RIR (`wrir_tensor`):
   - `SpectrogramTransform` → STFT spectrogram `(B, F, T)`
   - `ConformerEncoder` → room embedding `(B, hidden_dim)`
   - `WMEmbedderExtractor.wm_embedding(msg, emb)` — fuses message chunks (via learned codebook) into the room embedding
   - `RIRGenerator` → outputs watermarked RIR waveform `(B, 1, T)`

2. **`detect_step(wav, mode)`** — detects watermark presence and decodes bits from reverberant audio:
   - Spectrogram → second `ConformerEncoder` (inside `WMEmbedderExtractor`)
   - Linear head outputs `(msg_len + 1)` logits: first `msg_len` are bit logits, last one is watermark-existence logit
   - `mode='train'` returns raw logits; `mode='test'` returns hard decisions

**`DdpEchoMarkNet`** (in `train_ddp.py`) subclasses `EchoMarkNet` and adds a `forward(step=...)` dispatcher so DDP can wrap the model properly. Use `step='batch'` in the DDP loop.

**Losses:**
- `MSSTFT_Loss` — multi-scale spectrogram loss between predicted and target RIR
- `EDCLoss` — Schroeder Energy Decay Curve loss (log L1) between predicted and target RIR
- `WM_Hinge_Loss` — hinge loss on watermark existence and bit decoding
- `UW_Loss` — uncertainty weighting to balance `MSSTFT_Loss` and `EDCLoss` automatically

**Data** — three parallel dataloaders are zipped per batch: `audio` (LibriSpeech speech), `rir` (BUT ReverbDB + RIRS_NOISES), `noise` (RIRS_NOISES pointsource). RIR and noise loaders use `AudioSampler` (sampling with replacement) to match the length of the audio loader.

## Dataset Layout

```
<ROOT_PATH>/
  LibriSpeech/train-clean-100/, dev-clean/, test-clean/
  RIRS_NOISES/real_rirs_isotropic_noises/, pointsource_noises/
  BUT_ReverbDB/
  BUT_RIR_list.txt
  rir_list_corrected
  noise_list
```

Checkpoints are written to `train/checkpoints/<MMDD_HHMM>/` relative to the launch directory.
