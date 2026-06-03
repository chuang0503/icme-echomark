"""
Prepare lhotse manifests for LibriSpeech and RIRS_NOISES.

Usage:
    python prepare_manifests.py --data-root /path/to/data --output-dir train/data

Outputs (written to --output-dir):
    librispeech-recordings_dev-clean.jsonl.gz
    librispeech-recordings_test-clean.jsonl.gz
    rirs_noises_rir_recordings.jsonl.gz
    rirs_noises_noise_recordings.jsonl.gz

Run once per machine. Files are gitignored.
"""

import argparse
import os
import shlex
from pathlib import Path

from lhotse import RecordingSet
from lhotse.audio import Recording
from lhotse.recipes import prepare_librispeech


def parse_args():
    p = argparse.ArgumentParser(description="Build lhotse manifests")
    p.add_argument("--data-root", required=True, help="Root containing LibriSpeech/ and RIRS_NOISES/")
    p.add_argument("--output-dir", default="train/data", help="Where to write .jsonl.gz manifests")
    p.add_argument("--num-jobs", type=int, default=4)
    return p.parse_args()


def build_librispeech_manifests(data_root: Path, output_dir: Path, num_jobs: int):
    corpus_dir = data_root / "LibriSpeech"
    assert corpus_dir.exists(), f"LibriSpeech not found at {corpus_dir}"

    print(f"Preparing LibriSpeech from {corpus_dir} ...")
    manifests = prepare_librispeech(
        corpus_dir=corpus_dir,
        dataset_parts=["dev-clean", "test-clean"],
        output_dir=output_dir,
        num_jobs=num_jobs,
    )
    for part, m in manifests.items():
        print(f"  {part}: {len(m['recordings'])} recordings")


def _recordings_from_manifest_lines(lines: list[str], data_root: Path) -> RecordingSet:
    """Parse RIRS_NOISES-style manifest lines and build a RecordingSet.

    Each line is: [--key val ...] <relative/path/to/file.wav>
    The last whitespace-separated token is the relative file path.
    """
    recordings = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        tokens = shlex.split(line)
        rel_path = tokens[-1]
        full_path = data_root / rel_path
        if not full_path.exists():
            print(f"  WARNING: missing file {full_path}, skipping")
            continue
        recordings.append(Recording.from_file(str(full_path)))
    return RecordingSet.from_recordings(recordings)


def build_rirs_manifests(data_root: Path, output_dir: Path):
    rir_list = data_root / "rir_list_corrected"
    noise_list = data_root / "noise_list"
    assert rir_list.exists(), f"rir_list_corrected not found at {rir_list}"
    assert noise_list.exists(), f"noise_list not found at {noise_list}"

    print("Preparing RIRS_NOISES RIR manifest ...")
    rir_lines = rir_list.read_text().splitlines()
    rir_recs = _recordings_from_manifest_lines(rir_lines, data_root)
    out_path = output_dir / "rirs_noises_rir_recordings.jsonl.gz"
    rir_recs.to_file(str(out_path))
    print(f"  {len(rir_recs)} RIR recordings -> {out_path}")

    print("Preparing RIRS_NOISES noise manifest ...")
    noise_lines = noise_list.read_text().splitlines()
    noise_recs = _recordings_from_manifest_lines(noise_lines, data_root)
    out_path = output_dir / "rirs_noises_noise_recordings.jsonl.gz"
    noise_recs.to_file(str(out_path))
    print(f"  {len(noise_recs)} noise recordings -> {out_path}")


def main():
    args = parse_args()
    data_root = Path(args.data_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    build_librispeech_manifests(data_root, output_dir, args.num_jobs)
    build_rirs_manifests(data_root, output_dir)
    print("Done. All manifests written to", output_dir)


if __name__ == "__main__":
    main()
