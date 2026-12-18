#!/usr/bin/env python3
"""
Download the large, git-ignored project assets (vision model weights,
sensor calibrator, optional test videos, pitch deck) and, optionally, the
EuroSAT dataset.

Usage:
    python scripts/download_assets.py                # models + calibrator
    python scripts/download_assets.py --all          # + videos + pitch deck
    python scripts/download_assets.py --dataset      # + EuroSAT (ml/download_dataset.py)
    python scripts/download_assets.py --list

The base URL defaults to this repository's GitHub Release `assets-v1`
and can be overridden with CANSAT_ASSETS_URL (e.g. a Hugging Face Hub
`resolve/main` URL). Every file is verified against scripts/assets_manifest.json.

The app runs without any of these files: the backend falls back to
physics-only kinematics and rule-based vision when they are missing.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "scripts", "assets_manifest.json")
DEFAULT_URL = "https://github.com/Maneet-Bhuyan/cognitive-cansat/releases/download/assets-v1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def category(item):
    d = item["dest"]
    if d.endswith((".webm", ".mp4")):
        return "videos"
    if d.endswith(".pptx"):
        return "deck"
    return "models"


def fetch(item, base):
    dest = os.path.join(ROOT, *item["dest"].split("/"))
    if os.path.isfile(dest) and sha256(dest) == item["sha256"]:
        print(f"[OK]    {item['dest']} (already present)")
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"{base.rstrip('/')}/{item['asset']}"
    tmp = dest + ".part"
    print(f"[GET]   {url}")
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception as exc:
        print(f"[FAIL]  {item['asset']}: {exc}")
        if os.path.exists(tmp):
            os.remove(tmp)
        return False
    if sha256(tmp) != item["sha256"]:
        print(f"[FAIL]  checksum mismatch for {item['asset']}")
        os.remove(tmp)
        return False
    os.replace(tmp, dest)
    print(f"[OK]    {item['dest']}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="models + videos + pitch deck")
    ap.add_argument("--videos", action="store_true")
    ap.add_argument("--deck", action="store_true")
    ap.add_argument("--dataset", action="store_true", help="also fetch EuroSAT via ml/download_dataset.py")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    with open(MANIFEST, encoding="utf-8-sig") as fh:
        items = json.load(fh)
    if args.list:
        for it in items:
            print(f"{category(it):7s} {it['size']/1e6:8.1f} MB  {it['dest']}")
        return 0

    wanted = {"models"}
    if args.all:
        wanted |= {"videos", "deck"}
    if args.videos:
        wanted.add("videos")
    if args.deck:
        wanted.add("deck")

    base = os.environ.get("CANSAT_ASSETS_URL", DEFAULT_URL)
    ok = all([fetch(it, base) for it in items if category(it) in wanted])

    if args.dataset:
        ok = subprocess.call([sys.executable, os.path.join(ROOT, "ml", "download_dataset.py")]) == 0 and ok
    if not ok:
        print("\nSome assets could not be downloaded. The app still runs without them;"
              " set CANSAT_ASSETS_URL or retrain with the scripts in ml/.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
