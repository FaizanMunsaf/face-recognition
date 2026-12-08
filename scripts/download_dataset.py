#!/usr/bin/env python3
"""Download sample face images from the public LFW dataset (Labeled Faces in the Wild).

Saves full 250x250 colour images to data/image/lfw/<Person_Name>/NN.jpg, so you can
try enrollment and recognition without using anyone's private photos.
These files are git-ignored and never committed.

Examples:
  python scripts/download_dataset.py                 # 5 people, 6 images each
  python scripts/download_dataset.py --people 10 --per-person 4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.datasets import fetch_lfw_people


def main() -> None:
    ap = argparse.ArgumentParser(description="Download sample faces from LFW")
    ap.add_argument("--people", type=int, default=5, help="How many people to save")
    ap.add_argument("--per-person", type=int, default=6, help="Images per person")
    ap.add_argument("--min-faces", type=int, default=20, help="Only people with at least this many images in LFW")
    ap.add_argument("--out", type=Path, default=Path("data/image/lfw"), help="Output folder")
    args = ap.parse_args()

    print("Downloading LFW (about 200 MB the first time, cached in ~/scikit_learn_data)...")
    lfw = fetch_lfw_people(min_faces_per_person=args.min_faces, color=True, resize=1.0,
                           slice_=None, download_if_missing=True)
    images, targets, names = lfw.images, lfw.target, lfw.target_names

    saved = 0
    for person_idx in range(min(args.people, len(names))):
        name = str(names[person_idx]).replace(" ", "_")
        person_dir = args.out / name
        person_dir.mkdir(parents=True, exist_ok=True)
        idxs = np.where(targets == person_idx)[0][: args.per_person]
        for n, i in enumerate(idxs, 1):
            img = images[i]
            if img.max() <= 1.0:
                img = img * 255.0
            bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(person_dir / f"{n:02d}.jpg"), bgr)
            saved += 1
    print(f"Saved {saved} images to {args.out}/")
    print("Try:  python main.py enroll --name <Person_Name> --video <one of their images>  "
          "or   python main.py recognize --image " + str(args.out / "<Person_Name>/01.jpg"))


if __name__ == "__main__":
    main()
