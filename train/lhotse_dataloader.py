"""
Lhotse-based dataloader for EchoMark training.

Requires manifests built by prepare_manifests.py in train/data/.

Usage (smoke test):
    python lhotse_dataloader.py --data-dir train/data --data-root /path/to/data --split train
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from lhotse import CutSet, RecordingSet
from lhotse.dataset import SimpleCutSampler, ZipSampler
from torch.utils.data import DataLoader

SR = 16000
DURATION = 2
TARGET_LEN = SR * DURATION


# ---------------------------------------------------------------------------
# audio helpers
# ---------------------------------------------------------------------------

def pad_truncate_norm(wav: torch.Tensor, target_length: int) -> torch.Tensor:
    """wav: (1, T) -> (1, target_length), peak-normalized."""
    length = wav.shape[-1]
    if length > target_length:
        wav = wav[..., :target_length]
    elif length < target_length:
        wav = F.pad(wav, (0, target_length - length))
    wav = wav / (wav.abs().max() + 1e-8)
    return wav


def _load_speech(cut) -> torch.Tensor:
    """Return (1, TARGET_LEN) float tensor."""
    wav = torch.from_numpy(cut.load_audio()).float()  # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    return pad_truncate_norm(wav, TARGET_LEN)


def _load_rir(cut) -> tuple[torch.Tensor, int]:
    """Return ((1, TARGET_LEN), orig_length) where orig_length is samples after n0."""
    wav = torch.from_numpy(cut.load_audio()).float()  # (C, T)
    wav = wav[0]  # mono, (T,)
    n0 = torch.argmax(torch.abs(wav)).item()
    rir_trimmed = wav[n0:]
    orig_length = rir_trimmed.shape[0]
    return pad_truncate_norm(rir_trimmed.unsqueeze(0), TARGET_LEN), orig_length


def _load_noise(cut) -> torch.Tensor:
    """Return (1, TARGET_LEN) float tensor with circular padding."""
    wav = torch.from_numpy(cut.load_audio()).float()  # (C, T)
    wav = wav[0:1]  # mono, (1, T)
    T = wav.shape[-1]
    if T > TARGET_LEN:
        wav = wav[..., :TARGET_LEN]
    elif T < TARGET_LEN:
        wav = F.pad(wav, (0, TARGET_LEN - T), mode="circular")
    return wav


def add_noise(audio_batch: torch.Tensor, noise_batch: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    """
    audio_batch: (B, 1, T)
    noise_batch: (B, 1, T)
    snr_db:      (B, 1) or scalar tensor
    returns:     (B, 1, T)
    """
    audio_power = torch.norm(audio_batch, p=2, dim=-1, keepdim=True)
    noise_power = torch.norm(noise_batch, p=2, dim=-1, keepdim=True)
    if snr_db.dim() == 0:
        snr_db = snr_db.view(1, 1, 1)
    else:
        snr_db = snr_db.view(-1, 1, 1)
    factor = (audio_power / (10 ** (snr_db / 20))) / (noise_power + 1e-10)
    return audio_batch + factor * noise_batch


# ---------------------------------------------------------------------------
# lhotse Dataset
# ---------------------------------------------------------------------------

class EchoMarkDataset(torch.utils.data.Dataset):
    """Accepts a tuple of (audio_cuts, rir_cuts, noise_cuts) from ZipSampler."""

    def __getitem__(self, cuts_tuple):
        audio_cuts, rir_cuts, noise_cuts = cuts_tuple

        audio = torch.stack([_load_speech(c) for c in audio_cuts])

        rir_list, orig_len_list = zip(*[_load_rir(c) for c in rir_cuts])
        rir = torch.stack(list(rir_list))
        orig_length = torch.tensor(list(orig_len_list), dtype=torch.long)

        noise = torch.stack([_load_noise(c) for c in noise_cuts])

        return audio, rir, orig_length, noise


# ---------------------------------------------------------------------------
# CutSet helpers
# ---------------------------------------------------------------------------

def _speech_cuts(data_dir: Path, split: str) -> CutSet:
    part = "dev-clean" if split == "train" else "test-clean"
    recs = RecordingSet.from_file(str(data_dir / f"librispeech_recordings_{part}.jsonl.gz"))
    return CutSet.from_manifests(recordings=recs)


def _rir_cuts(data_dir: Path) -> CutSet:
    recs = RecordingSet.from_file(str(data_dir / "rirs_noises_rir_recordings.jsonl.gz"))
    return CutSet.from_manifests(recordings=recs).repeat()  # infinite


def _noise_cuts(data_dir: Path) -> CutSet:
    recs = RecordingSet.from_file(str(data_dir / "rirs_noises_noise_recordings.jsonl.gz"))
    return CutSet.from_manifests(recordings=recs).repeat()  # infinite


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_dataloader(
    data_dir: str | Path,
    split: str = "train",
    batch_size: int = 16,
    num_workers: int = 8,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    seed: int = 42,
) -> DataLoader:
    """Single DataLoader for one split. Yields (audio, rir, orig_length, noise)."""
    data_dir = Path(data_dir)
    shuffle = split == "train"

    audio_cuts = _speech_cuts(data_dir, split)
    rir_cuts = _rir_cuts(data_dir)
    noise_cuts = _noise_cuts(data_dir)

    audio_sampler = SimpleCutSampler(audio_cuts, max_cuts=batch_size, shuffle=shuffle, drop_last=True, seed=seed)
    rir_sampler = SimpleCutSampler(rir_cuts, max_cuts=batch_size, shuffle=True, seed=seed + 1)
    noise_sampler = SimpleCutSampler(noise_cuts, max_cuts=batch_size, shuffle=True, seed=seed + 2)

    zip_sampler = ZipSampler(audio_sampler, rir_sampler, noise_sampler, merge_batches=False)

    return DataLoader(
        dataset=EchoMarkDataset(),
        sampler=zip_sampler,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        collate_fn=lambda x: x,
    )


def get_dataloader_ddp(
    data_dir: str | Path,
    split: str = "train",
    batch_size: int = 16,
    num_workers: int = 8,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """DDP variant. Audio is partitioned across ranks; RIR/noise are independently shuffled per rank."""
    data_dir = Path(data_dir)
    shuffle = split == "train"

    audio_cuts = _speech_cuts(data_dir, split)
    rir_cuts = _rir_cuts(data_dir)
    noise_cuts = _noise_cuts(data_dir)

    audio_sampler = SimpleCutSampler(
        audio_cuts, max_cuts=batch_size, shuffle=shuffle, drop_last=True,
        seed=seed, rank=rank, world_size=world_size,
    )
    rir_sampler = SimpleCutSampler(rir_cuts, max_cuts=batch_size, shuffle=True, seed=seed + 1 + rank)
    noise_sampler = SimpleCutSampler(noise_cuts, max_cuts=batch_size, shuffle=True, seed=seed + 2 + rank)

    zip_sampler = ZipSampler(audio_sampler, rir_sampler, noise_sampler, merge_batches=False)

    return DataLoader(
        dataset=EchoMarkDataset(),
        sampler=zip_sampler,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        collate_fn=lambda x: x,
    )


def set_epoch(loader: DataLoader, epoch: int):
    """Call before each epoch to re-seed samplers (replaces sampler.set_epoch in DDP)."""
    sampler = loader.sampler
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)


# ---------------------------------------------------------------------------
# smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="train/data")
    p.add_argument("--data-root", required=True, help="Dataset root (same as prepare_manifests --data-root)")
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    loader = get_dataloader(
        data_dir=args.data_dir,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print(f"Split: {args.split}")
    for i, (audio, rir, orig_length, noise) in enumerate(loader):
        print(f"  batch {i}: audio={tuple(audio.shape)}  rir={tuple(rir.shape)}  "
              f"orig_length={orig_length.tolist()}  noise={tuple(noise.shape)}")
        assert audio.shape == (args.batch_size, 1, TARGET_LEN)
        assert rir.shape == (args.batch_size, 1, TARGET_LEN)
        assert noise.shape == (args.batch_size, 1, TARGET_LEN)
        assert orig_length.shape == (args.batch_size,)
        if i >= 2:
            break
    print("Smoke test passed.")
