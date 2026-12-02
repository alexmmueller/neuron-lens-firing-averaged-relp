"""Fetch the exact pinned Hugging Face artifacts into ./artifacts.

Public anonymous access; no HF token required. Pins are from PROVENANCE.md
and `lab_artifacts.baseline_pins`. Downloads are explicit — nothing runs
until you pass --artifact-root and --layers.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from lab_artifacts import ArtifactStore, baseline_pins  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifact-root', required=True, type=Path)
    ap.add_argument('--layers', nargs='+', type=int, default=[1, 2, 3])
    args = ap.parse_args()
    args.artifact_root.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.artifact_root)
    for pin in baseline_pins(tuple(args.layers)):
        print(f'fetching {pin.repo} @ {pin.revision[:12]} :: {pin.filename} ({pin.size:,} B)', flush=True)
        path = store.fetch(pin, allow_downloads=True)
        print(f'  -> {path}', flush=True)
    print('done.')


if __name__ == '__main__':
    main()
