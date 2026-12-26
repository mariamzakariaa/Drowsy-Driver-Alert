# Handoff: Drowsy Driver Alert (MRL Eye + YawDD)

- **YawDD clean split:** `data/splits/yawdd/manifest.csv` (9,942 `80x80` grayscale crops, zero subject overlap across train/val/test)
  - `train`: 5,044 `no_yawn`, 1,905 `yawn`
  - `val`: 909 `no_yawn`, 402 `yawn`
  - `test`: 1,186 `no_yawn`, 496 `yawn`
- **Preprocessing:** `src/prepare_yawdd.py` (face-first ROI extraction, brightness/clip/Laplacian filters, `BORDER_REPLICATE` square padding, `0.18–0.82` x / `0.55–0.98` y mouth ROI)
- **Baseline reference:** `yawdd_clean` LogReg test accuracy 62.0%, F1 0.338 (linear pixel baseline; ready for CNN / transfer learning)
- **Compliance:** Research-only; cross-check any YawDD screenshots against `Table1.pdf` and `Table2.pdf` before reporting.
