import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, ShieldAlert } from 'lucide-react';
import { ControlsPanel, type InputSourceMode } from './components/ControlsPanel';
import { StatusPanels } from './components/StatusPanels';
import { WebcamMonitor } from './components/WebcamMonitor';
import { useAlarm } from './hooks/useAlarm';
import type { HealthResponse, PredictResponse, ThresholdConfig } from './types';

export function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const videoUrlRef = useRef<string | null>(null);
  const inFlightRef = useRef(false);

  const [sourceMode, setSourceMode] = useState<InputSourceMode>('webcam');
  const [videoFileName, setVideoFileName] = useState<string | null>(null);
  const [isMonitoring, setIsMonitoring] = useState(false);
  const [muted, setMuted] = useState(false);
  const [fps, setFps] = useState(10);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [config, setConfig] = useState<ThresholdConfig | null>(null);
  const [latest, setLatest] = useState<PredictResponse | null>(null);

  const alarmActive = Boolean(isMonitoring && latest?.temporal.alarm_active);
  const { unlockAudio } = useAlarm(alarmActive, muted);

  const fetchHealthAndConfig = useCallback(async () => {
    try {
      const [healthRes, configRes] = await Promise.all([
        fetch('/api/health'),
        fetch('/api/config'),
      ]);
      if (healthRes.ok) {
        setHealth((await healthRes.json()) as HealthResponse);
        setBackendError(null);
      }
      if (configRes.ok) {
        setConfig((await configRes.json()) as ThresholdConfig);
      }
    } catch {
      setBackendError('Unable to reach FastAPI backend on /api. Ensure uvicorn is running.');
    }
  }, []);

  useEffect(() => {
    void fetchHealthAndConfig();
  }, [fetchHealthAndConfig]);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      if (sourceMode === 'webcam') {
        videoRef.current.srcObject = null;
      }
    }
  }, [sourceMode]);

  const clearVideoFile = useCallback(() => {
    if (videoUrlRef.current) {
      URL.revokeObjectURL(videoUrlRef.current);
      videoUrlRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.removeAttribute('src');
      videoRef.current.load();
    }
    setVideoFileName(null);
  }, []);

  const handleReset = useCallback(async () => {
    try {
      const res = await fetch('/api/reset', { method: 'POST' });
      if (res.ok) {
        const temporal = await res.json();
        setLatest((prev) => (prev ? { ...prev, temporal } : null));
      }
    } catch {
      setBackendError('Failed to reset monitoring statistics.');
    }
  }, []);

  const handleChangeSourceMode = useCallback(
    (mode: InputSourceMode) => {
      if (mode === sourceMode) return;
      setIsMonitoring(false);
      stopCamera();
      if (mode === 'webcam') {
        clearVideoFile();
      } else if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      setCameraError(null);
      setSourceMode(mode);
      void handleReset();
    },
    [clearVideoFile, handleReset, sourceMode, stopCamera]
  );

  const handleSelectVideoFile = useCallback(
    (file: File) => {
      setIsMonitoring(false);
      stopCamera();
      clearVideoFile();

      const objectUrl = URL.createObjectURL(file);
      videoUrlRef.current = objectUrl;
      setVideoFileName(file.name);
      setCameraError(null);

      if (videoRef.current) {
        videoRef.current.srcObject = null;
        videoRef.current.src = objectUrl;
        videoRef.current.load();
      }
      void handleReset();
    },
    [clearVideoFile, handleReset, stopCamera]
  );

  const handleStart = useCallback(async () => {
    unlockAudio();
    setCameraError(null);

    if (sourceMode === 'video') {
      if (!videoUrlRef.current || !videoRef.current) {
        setCameraError('Please select a video file first.');
        return;
      }
      try {
        videoRef.current.srcObject = null;
        if (videoRef.current.src !== videoUrlRef.current) {
          videoRef.current.src = videoUrlRef.current;
        }
        await videoRef.current.play();
        setIsMonitoring(true);
        void fetchHealthAndConfig();
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Unable to play selected video file.';
        setCameraError(msg);
        setIsMonitoring(false);
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.removeAttribute('src');
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setIsMonitoring(true);
      void fetchHealthAndConfig();
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Permission denied or no webcam available.';
      setCameraError(msg);
      setIsMonitoring(false);
    }
  }, [fetchHealthAndConfig, sourceMode, unlockAudio]);

  const handleStop = useCallback(() => {
    setIsMonitoring(false);
    stopCamera();
  }, [stopCamera]);

  const handleUpdateConfig = useCallback(async (patch: Partial<ThresholdConfig>) => {
    try {
      const res = await fetch('/api/config', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      if (res.ok) {
        setConfig((await res.json()) as ThresholdConfig);
      }
    } catch {
      setBackendError('Failed to update threshold configuration.');
    }
  }, []);

  // Continuous self-scheduling frame capture & inference loop (no skipped interval ticks)
  useEffect(() => {
    if (!isMonitoring) return;

    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement('canvas');
    }

    let cancelled = false;
    let timeoutId: number | null = null;
    const minIntervalMs = Math.max(50, Math.round(1000 / fps));

    const captureBlob = (canvas: HTMLCanvasElement): Promise<Blob | null> =>
      new Promise((resolve) => {
        canvas.toBlob((blob) => resolve(blob), 'image/jpeg', 0.7);
      });

    const loop = async () => {
      if (cancelled) return;
      const startedAt = performance.now();
      const video = videoRef.current;
      const canvas = captureCanvasRef.current;

      if (video && canvas && video.readyState >= 2 && video.videoWidth > 0 && !video.paused) {
        const targetWidth = Math.min(360, video.videoWidth);
        const targetHeight = Math.round((video.videoHeight / video.videoWidth) * targetWidth);
        canvas.width = targetWidth;
        canvas.height = targetHeight;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(video, 0, 0, targetWidth, targetHeight);
          const blob = await captureBlob(canvas);
          if (blob && !cancelled) {
            try {
              const form = new FormData();
              form.append('file', blob, 'frame.jpg');
              const res = await fetch('/api/predict', {
                method: 'POST',
                body: form,
              });
              if (res.ok && !cancelled) {
                const data = (await res.json()) as PredictResponse;
                setLatest(data);
                setBackendError(null);
              }
            } catch {
              if (!cancelled) {
                setBackendError('Lost connection to inference backend.');
              }
            }
          }
        }
      }

      if (!cancelled) {
        const elapsed = performance.now() - startedAt;
        const delay = Math.max(0, minIntervalMs - elapsed);
        timeoutId = window.setTimeout(() => void loop(), delay);
      }
    };

    void loop();

    return () => {
      cancelled = true;
      if (timeoutId !== null) {
        window.clearTimeout(timeoutId);
      }
      inFlightRef.current = false;
    };
  }, [isMonitoring, fps]);

  useEffect(() => {
    return () => {
      stopCamera();
      clearVideoFile();
    };
  }, [clearVideoFile, stopCamera]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto flex max-w-7xl flex-col gap-5 px-4 py-6 sm:px-6 lg:px-8">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-500/15 text-sky-400 ring-1 ring-sky-500/30">
              <ShieldAlert className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white">
                Drowsy Driver Alert System
              </h1>
              <p className="text-xs text-slate-400">
                Real-time MediaPipe Face Mesh + Dual MobileNetV2 Temporal Monitoring
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span
              className={`rounded-full px-3 py-1 font-medium ${
                health?.models_ready
                  ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                  : 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30'
              }`}
            >
              {health?.models_ready
                ? `Models Ready (${health.device})`
                : 'Model Checkpoints Not Loaded'}
            </span>
          </div>
        </header>

        {/* Backend / Checkpoint Warning Banner */}
        {(backendError || (health && !health.models_ready)) && (
          <div className="flex items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div className="space-y-1">
              {backendError && <p className="font-medium">{backendError}</p>}
              {health && !health.models_ready && (
                <div>
                  <p className="font-semibold">
                    Model checkpoints are currently configured as placeholders:
                  </p>
                  {health.eye_model.error && <p>• Eye model: {health.eye_model.error}</p>}
                  {health.mouth_model.error && <p>• Mouth model: {health.mouth_model.error}</p>}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Controls */}
        <ControlsPanel
          sourceMode={sourceMode}
          videoFileName={videoFileName}
          isMonitoring={isMonitoring}
          muted={muted}
          fps={fps}
          config={config}
          onChangeSourceMode={handleChangeSourceMode}
          onSelectVideoFile={handleSelectVideoFile}
          onStart={() => void handleStart()}
          onStop={handleStop}
          onToggleMute={() => setMuted((m) => !m)}
          onReset={() => void handleReset()}
          onChangeFps={setFps}
          onUpdateConfig={handleUpdateConfig}
        />

        {/* Main Dashboard Grid */}
        <main className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <WebcamMonitor
              videoRef={videoRef}
              sourceMode={sourceMode}
              videoFileName={videoFileName}
              isMonitoring={isMonitoring}
              cameraError={cameraError}
              faceDetected={latest?.face_detected ?? false}
              regions={latest?.regions ?? null}
              drowsinessStatus={latest?.temporal.drowsiness_status ?? 'Normal'}
              triggerReasons={latest?.temporal.trigger_reasons ?? []}
              onRestartVideo={() => void handleReset()}
            />
          </div>
          <div className="lg:col-span-5">
            <StatusPanels latest={latest} config={config} isMonitoring={isMonitoring} />
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;
