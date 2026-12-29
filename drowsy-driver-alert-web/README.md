# Drowsy Driver Alert System

Real-time driver drowsiness detection web application using:
- **Frontend:** React + TypeScript + Tailwind CSS + Web Audio API alarm
- **Backend:** Python FastAPI + MediaPipe Face Mesh + PyTorch MobileNetV2 (Eye & Mouth models)

## 1. Configure Model Checkpoints

Copy `backend/.env.example` to `backend/.env` and set your trained MobileNetV2 checkpoint paths (or place your `.pth` files in `backend/models/`):

```env
EYE_MODEL_PATH=./models/eye_mobilenetv2.pth
MOUTH_MODEL_PATH=./models/mouth_mobilenetv2.pth
```

Both checkpoints are loaded **once** at backend startup and automatically read class mappings (`idx_to_class`, `class_to_idx`, or `classes`) stored in the checkpoint.

## 2. Run the Backend

```powershell
cd drowsy-driver-alert-web\backend
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Run backend tests:

```powershell
cd drowsy-driver-alert-web\backend
.venv\Scripts\python -m pytest -v
```

## 3. Run the Frontend

```powershell
cd drowsy-driver-alert-web\frontend
npm run dev
```

Open `http://localhost:5173` in your browser, allow webcam access, and click **Start Monitoring**.
