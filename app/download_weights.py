"""Download the head checkpoints (*.pt) from Hugging Face Hub into app/models/.

Usage:  python app/download_weights.py
The metadata (contract.json, vocabulary.json, predictions) is already in this repository;
only the weights are fetched.
"""
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "AntoniusJeffri/indonesian-multimodal-hoax-detection"
TARGET = Path(__file__).resolve().parent / "models"

if __name__ == "__main__":
    snapshot_download(REPO_ID, local_dir=TARGET, allow_patterns=["*.pt"])
    found = sorted(p.relative_to(TARGET).as_posix() for p in TARGET.rglob("best.pt"))
    print(f"{len(found)} checkpoints in {TARGET}:")
    for name in found:
        print("  ", name)
