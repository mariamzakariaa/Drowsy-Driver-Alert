import argparse
import re
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


def compute_mar(landmarks) -> float:
    upper = np.array([landmarks[13].x, landmarks[13].y])
    lower = np.array([landmarks[14].x, landmarks[14].y])
    left = np.array([landmarks[61].x, landmarks[61].y])
    right = np.array([landmarks[291].x, landmarks[291].y])
    horiz = np.linalg.norm(right - left)
    if horiz < 1e-6:
        return 0.0
    return float(np.linalg.norm(lower - upper) / horiz)


def parse_frame_idx(crop_path: str) -> int:
    m = re.search(r"_f(\d+)\.png$", crop_path)
    return int(m.group(1)) if m else -1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/splits/yawdd/manifest.csv")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--model", default="models/face_landmarker.task")
    parser.add_argument("--mar-threshold", type=float, default=0.35)
    parser.add_argument("--out-dir", default="data/splits/yawdd_v2")
    args = parser.parse_args()

    repo_root = Path(args.repo_root)
    df = pd.read_csv(args.manifest).copy()
    df["frame_idx"] = df["crop_path"].map(parse_frame_idx)
    video_splits = df.groupby("source_video")["split"].first().to_dict()

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )

    out_root = Path(args.out_dir)
    kept_rows = []
    stats = {
        "no_yawn_kept": 0,
        "yawn_kept": 0,
        "yawn_dropped_low_mar": 0,
        "yawn_no_face": 0,
        "missing_video": 0,
        "missing_crop": 0,
    }

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for video_rel, grp in df.groupby("source_video"):
            video_path = repo_root / str(video_rel)
            if not video_path.exists():
                stats["missing_video"] += len(grp)
                continue

            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            wanted = {
                int(r["frame_idx"]): r
                for _, r in grp.iterrows()
                if int(r["frame_idx"]) >= 0
            }
            max_frame = max(wanted) if wanted else -1

            frame_i = 0
            while frame_i <= max_frame:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_i in wanted:
                    row = wanted[frame_i]
                    label = str(row["label"])
                    split = str(video_splits[video_rel])
                    src_crop = repo_root / str(row["crop_path"])
                    if not src_crop.exists():
                        stats["missing_crop"] += 1
                        frame_i += 1
                        continue

                    keep = True
                    mar = np.nan
                    status = "no_yawn_kept"

                    if label == "yawn":
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        res = landmarker.detect(
                            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                        )
                        if not res.face_landmarks:
                            keep = False
                            status = "yawn_no_face"
                            stats["yawn_no_face"] += 1
                        else:
                            mar = compute_mar(res.face_landmarks[0])
                            if mar >= args.mar_threshold:
                                keep = True
                                status = "yawn_kept"
                                stats["yawn_kept"] += 1
                            else:
                                keep = False
                                status = "yawn_dropped_low_mar"
                                stats["yawn_dropped_low_mar"] += 1
                    else:
                        stats["no_yawn_kept"] += 1

                    if keep:
                        dst_crop = out_root / split / label / src_crop.name
                        dst_crop.parent.mkdir(parents=True, exist_ok=True)
                        dst_crop.write_bytes(src_crop.read_bytes())

                        new_row = row.to_dict()
                        new_row["crop_path"] = str(dst_crop)
                        new_row["mar"] = mar
                        new_row["mar_status"] = status
                        kept_rows.append(new_row)

                frame_i += 1
            cap.release()

    out_df = pd.DataFrame(kept_rows)
    out_root.mkdir(parents=True, exist_ok=True)
    out_manifest = out_root / "manifest_v2_mar.csv"
    out_df.to_csv(out_manifest, index=False)
    print("STATS:", stats)
    if not out_df.empty:
        print(out_df.groupby(["split", "label"]).size())
    print(f"Wrote {len(out_df)} rows -> {out_manifest}")


if __name__ == "__main__":
    main()
