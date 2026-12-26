import argparse
import csv
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2


VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}


def parse_video_meta(path: Path, root: Path):
    rel_parts = [p.lower() for p in path.relative_to(root).parts]
    camera = "dash" if "dash" in rel_parts else ("mirror" if "mirror" in rel_parts else "other")

    stem = path.stem.lower()
    m = re.match(r"^(\d+)", stem)
    subject_id = f"{camera}_{m.group(1)}" if m else f"{camera}_{stem}"

    has_yawn = "yawn" in stem
    has_talk = "talk" in stem
    has_normal = "normal" in stem

    if has_yawn and not (has_talk or has_normal):
        label = "yawn"
    elif (has_talk or has_normal) and not has_yawn:
        label = "no_yawn"
    else:
        # Skips mixed clips (e.g., Talking&Yawning) and un-suffixed clips (e.g., 1-MaleGlasses.avi)
        label = "skipped"

    return {
        "path": path,
        "camera": camera,
        "subject_id": subject_id,
        "label": label,
    }


def is_valid_crop(crop, min_mean=25.0, max_mean=215.0, max_clip_ratio=0.15, min_lap_var=35.0):
    if crop is None or crop.size == 0:
        return False
    h, w = crop.shape[:2]
    if h < 16 or w < 16:
        return False
    mean_val = float(crop.mean())
    if mean_val < min_mean or mean_val > max_mean:
        return False
    if float((crop >= 250).mean()) > max_clip_ratio:
        return False
    lap_var = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    return lap_var >= min_lap_var


def pad_to_square(gray_crop):
    h, w = gray_crop.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    return cv2.copyMakeBorder(gray_crop, top, bottom, left, right, cv2.BORDER_REPLICATE)


def crop_mouth(frame, face_cascade, min_face_ratio=0.18):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    min_side = max(80, int(min(h_img, w_img) * min_face_ratio))

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.12, minNeighbors=6, minSize=(min_side, min_side)
    )
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])

    # Lower mouth ROI inside the detected face box (slightly wider/lower to avoid lip clipping)
    mx1 = max(0, x + int(0.18 * w))
    mx2 = min(w_img, x + int(0.82 * w))
    my1 = max(0, y + int(0.55 * h))
    my2 = min(h_img, y + int(0.98 * h))

    crop = gray[my1:my2, mx1:mx2]
    if not is_valid_crop(crop):
        return None

    return pad_to_square(crop)


def assign_subject_splits(records, seed=42, train_ratio=0.70, val_ratio=0.15):
    subjects = sorted({r["subject_id"] for r in records})
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    split_map = {}
    for i, subj in enumerate(subjects):
        if i < n_train:
            split_map[subj] = "train"
        elif i < n_train + n_val:
            split_map[subj] = "val"
        else:
            split_map[subj] = "test"
    return split_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw/yawdd")
    parser.add_argument("--out-dir", default="data/splits/yawdd")
    parser.add_argument("--every", type=int, default=5, help="Sample every Nth frame")
    parser.add_argument("--max-per-video", type=int, default=60)
    parser.add_argument("--image-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--clean-out", action="store_true", help="Remove existing out-dir before writing")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    if args.clean_out and out_dir.exists():
        shutil.rmtree(out_dir)

    videos = [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    records = [parse_video_meta(p, raw_dir) for p in videos]

    skipped = [
        r for r in records
        if r["label"] not in {"yawn", "no_yawn"} and not (args.include_mixed and r["label"] == "mixed")
    ]
    usable = [r for r in records if r not in skipped]

    print("Parsed label counts:", Counter(r["label"] for r in records))
    if not usable:
        raise RuntimeError(f"No usable YawDD videos found under {raw_dir}")

    split_map = assign_subject_splits(usable, seed=args.seed)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    manifest_rows = []
    saved_counts = Counter()
    rejected_frames = 0

    for rec in usable:
        split = split_map[rec["subject_id"]]
        label = rec["label"]
        out_folder = out_dir / split / label
        out_folder.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(rec["path"]))
        if not cap.isOpened():
            continue

        frame_idx = 0
        saved_for_video = 0
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{rec['camera']}_{rec['path'].stem}")

        while saved_for_video < args.max_per_video:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % args.every == 0:
                crop = crop_mouth(frame, face_cascade)
                if crop is None:
                    rejected_frames += 1
                    frame_idx += 1
                    continue

                interp = cv2.INTER_AREA if crop.shape[0] >= args.image_size else cv2.INTER_LINEAR
                resized = cv2.resize(crop, (args.image_size, args.image_size), interpolation=interp)

                out_name = f"{rec['subject_id']}_{safe_stem}_f{frame_idx:05d}.png"
                out_path = out_folder / out_name
                cv2.imwrite(str(out_path), resized)

                saved_for_video += 1
                saved_counts[(split, label)] += 1
                manifest_rows.append({
                    "split": split,
                    "label": label,
                    "subject_id": rec["subject_id"],
                    "camera": rec["camera"],
                    "source_video": str(rec["path"]),
                    "crop_path": str(out_path),
                })
            frame_idx += 1

        cap.release()

    manifest_path = out_dir / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "label", "subject_id", "camera", "source_video", "crop_path"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Usable videos: {len(usable)} | Skipped (mixed/unknown): {len(skipped)}")
    print(f"Total crops saved: {len(manifest_rows)} | Rejected frames: {rejected_frames}")
    print(f"Manifest -> {manifest_path}")
    for (split, label), count in sorted(saved_counts.items()):
        print(f"  {split}/{label}: {count}")


if __name__ == "__main__":
    main()
