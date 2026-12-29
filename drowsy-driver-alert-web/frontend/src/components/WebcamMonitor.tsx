import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  Film,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  SkipBack,
  SkipForward,
} from 'lucide-react';
import type { BoundingBox, DrowsinessStatus, FaceRegions } from '../types';
import type { InputSourceMode } from './ControlsPanel';

interface WebcamMonitorProps {
  videoRef: React.RefObject<HTMLVideoElement>;
  sourceMode: InputSourceMode;
  videoFileName: string | null;
  isMonitoring: boolean;
  cameraError: string | null;
  faceDetected: boolean;
  regions: FaceRegions | null;
  drowsinessStatus: DrowsinessStatus;
  triggerReasons: string[];
  onRestartVideo?: () => void;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const mins = Math.floor(sec / 60);
  const secs = Math.floor(sec % 60);
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function drawBox(
  ctx: CanvasRenderingContext2D,
  box: BoundingBox,
  width: number,
  height: number,
  color: string,
  label: string
) {
  const x = box.x * width;
  const y = box.y * height;
  const w = box.width * width;
  const h = box.height * height;

  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.strokeRect(x, y, w, h);

  ctx.fillStyle = color;
  ctx.font = '600 11px ui-sans-serif, system-ui, sans-serif';
  const textWidth = ctx.measureText(label).width;
  const labelY = Math.max(14, y - 4);
  ctx.fillRect(x, labelY - 12, textWidth + 8, 15);
  ctx.fillStyle = '#0f172a';
  ctx.fillText(label, x + 4, labelY - 1);
}

export function WebcamMonitor({
  videoRef,
  sourceMode,
  videoFileName,
  isMonitoring,
  cameraError,
  faceDetected,
  regions,
  drowsinessStatus,
  triggerReasons,
  onRestartVideo,
}: WebcamMonitorProps) {
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const [videoDims, setVideoDims] = useState<{ w: number; h: number }>({ w: 16, h: 9 });
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [isPaused, setIsPaused] = useState(true);
  const [loopVideo, setLoopVideo] = useState(true);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    const handleLoadedMetadata = () => {
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        setVideoDims({ w: video.videoWidth, h: video.videoHeight });
      }
      setDuration(Number.isFinite(video.duration) ? video.duration : 0);
      setCurrentTime(video.currentTime || 0);
    };

    const handleTimeUpdate = () => {
      setCurrentTime(video.currentTime || 0);
    };

    const handlePlayState = () => {
      setIsPaused(video.paused);
    };

    video.addEventListener('loadedmetadata', handleLoadedMetadata);
    video.addEventListener('resize', handleLoadedMetadata);
    video.addEventListener('timeupdate', handleTimeUpdate);
    video.addEventListener('play', handlePlayState);
    video.addEventListener('pause', handlePlayState);
    video.addEventListener('ended', handlePlayState);

    return () => {
      video.removeEventListener('loadedmetadata', handleLoadedMetadata);
      video.removeEventListener('resize', handleLoadedMetadata);
      video.removeEventListener('timeupdate', handleTimeUpdate);
      video.removeEventListener('play', handlePlayState);
      video.removeEventListener('pause', handlePlayState);
      video.removeEventListener('ended', handlePlayState);
    };
  }, [videoRef]);

  useEffect(() => {
    if (sourceMode === 'webcam') {
      setVideoDims({ w: 16, h: 9 });
      setCurrentTime(0);
      setDuration(0);
    }
  }, [sourceMode]);

  const handleTogglePlayPause = () => {
    const video = videoRef.current;
    if (!video) return;
    if (video.paused) {
      void video.play();
    } else {
      video.pause();
    }
  };

  const handleRestart = () => {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = 0;
    setCurrentTime(0);
    onRestartVideo?.();
  };

  const handleSkip = (deltaSec: number) => {
    const video = videoRef.current;
    if (!video) return;
    const maxTime = Number.isFinite(video.duration) ? video.duration : 0;
    const next = Math.min(maxTime, Math.max(0, video.currentTime + deltaSec));
    video.currentTime = next;
    setCurrentTime(next);
  };

  const handleSeek = (nextTime: number) => {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = nextTime;
    setCurrentTime(nextTime);
  };

  useEffect(() => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);

    if (!isMonitoring || !faceDetected || !regions) return;

    if (regions.left_eye) {
      drawBox(ctx, regions.left_eye, w, h, '#38bdf8', 'Left Eye');
    }
    if (regions.right_eye) {
      drawBox(ctx, regions.right_eye, w, h, '#38bdf8', 'Right Eye');
    }
    if (regions.mouth) {
      drawBox(ctx, regions.mouth, w, h, '#a78bfa', 'Mouth');
    }
  }, [isMonitoring, faceDetected, regions, videoRef]);

  const isDrowsy = drowsinessStatus === 'Drowsy';
  const isWarning = drowsinessStatus === 'Warning';

  return (
    <div
      className={`relative overflow-hidden rounded-2xl border bg-slate-900/90 transition-all ${
        isDrowsy
          ? 'drowsy-alert-ring border-red-500'
          : isWarning
            ? 'border-amber-500/80'
            : 'border-slate-800'
      }`}
    >
      {/* Top status bar */}
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
        <div className="flex items-center gap-2">
          {sourceMode === 'video' ? (
            <Film className="h-4 w-4 text-sky-400" />
          ) : (
            <Camera className="h-4 w-4 text-sky-400" />
          )}
          <span className="text-sm font-semibold text-slate-100">
            {sourceMode === 'video'
              ? `Video Feed${videoFileName ? ` — ${videoFileName}` : ''}`
              : 'Live Driver Feed'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {isMonitoring ? (
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                faceDetected
                  ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                  : 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  faceDetected ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              {faceDetected ? 'Face Detected' : 'No Face Detected'}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-800 px-2.5 py-0.5 text-xs font-medium text-slate-400">
              Standby
            </span>
          )}
        </div>
      </div>

      {/* Video + Canvas Overlay (matched to exact video aspect ratio, zero cropping) */}
      <div className="flex w-full justify-center bg-slate-950">
        <div
          className="relative w-full max-h-[70vh]"
          style={{ aspectRatio: `${videoDims.w} / ${videoDims.h}` }}
        >
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            loop={sourceMode === 'video' && loopVideo}
            className={`h-full w-full object-contain ${isMonitoring || (sourceMode === 'video' && videoFileName) ? 'opacity-100' : 'opacity-20'}`}
          />
          <canvas
            ref={overlayRef}
            className="pointer-events-none absolute inset-0 h-full w-full object-contain"
          />

          {!isMonitoring && !cameraError && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-slate-950/55 text-slate-400">
              {sourceMode === 'video' ? (
                <Film className="h-10 w-10 text-slate-500" />
              ) : (
                <CameraOff className="h-10 w-10 text-slate-600" />
              )}
              <p className="text-sm font-medium text-slate-300">
                {sourceMode === 'video'
                  ? videoFileName
                    ? 'Video ready for monitoring'
                    : 'No video file selected'
                  : 'Camera monitoring is stopped'}
              </p>
              <p className="text-xs text-slate-500">
                {sourceMode === 'video' && !videoFileName
                  ? 'Click "Choose Video" above, then click "Start Monitoring"'
                  : 'Click "Start Monitoring" to begin live inference'}
              </p>
            </div>
          )}

          {cameraError && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-slate-950/90 p-6 text-center">
              <AlertTriangle className="h-9 w-9 text-red-400" />
              <p className="text-sm font-semibold text-red-300">Webcam Access Error</p>
              <p className="max-w-md text-xs text-slate-400">{cameraError}</p>
            </div>
          )}

          {isMonitoring && isDrowsy && (
            <div className="absolute inset-x-4 bottom-4 flex items-center justify-between gap-3 rounded-xl border border-red-500/70 bg-red-950/90 px-4 py-3 text-red-100 shadow-lg backdrop-blur">
              <div className="flex items-center gap-2.5">
                <AlertTriangle className="h-5 w-5 shrink-0 animate-bounce text-red-400" />
                <div>
                  <p className="text-sm font-bold tracking-wide uppercase">Drowsiness Alert</p>
                  <p className="text-xs text-red-200">
                    {triggerReasons.join(' • ') || 'Driver drowsiness detected'}
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Video Playback Controls (Video File mode) */}
      {sourceMode === 'video' && videoFileName && (
        <div className="flex flex-wrap items-center gap-3 border-t border-slate-800 bg-slate-900/95 px-4 py-2.5">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={handleRestart}
              title="Restart from beginning"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Restart
            </button>
            <button
              type="button"
              onClick={() => handleSkip(-5)}
              title="Back 5 seconds"
              className="rounded-lg border border-slate-700 bg-slate-800 p-1.5 text-slate-200 transition hover:bg-slate-700 cursor-pointer"
            >
              <SkipBack className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={handleTogglePlayPause}
              title={isPaused ? 'Play' : 'Pause'}
              className="rounded-lg bg-sky-500 p-1.5 text-slate-950 transition hover:bg-sky-400 cursor-pointer"
            >
              {isPaused ? (
                <Play className="h-3.5 w-3.5 fill-current" />
              ) : (
                <Pause className="h-3.5 w-3.5 fill-current" />
              )}
            </button>
            <button
              type="button"
              onClick={() => handleSkip(5)}
              title="Forward 5 seconds"
              className="rounded-lg border border-slate-700 bg-slate-800 p-1.5 text-slate-200 transition hover:bg-slate-700 cursor-pointer"
            >
              <SkipForward className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex flex-1 items-center gap-2.5 min-w-[160px]">
            <span className="font-mono text-xs text-slate-400">{formatTime(currentTime)}</span>
            <input
              type="range"
              min={0}
              max={duration || 0}
              step={0.1}
              value={Math.min(currentTime, duration || 0)}
              onChange={(e) => handleSeek(Number(e.target.value))}
              className="h-1.5 flex-1 cursor-pointer accent-sky-400"
            />
            <span className="font-mono text-xs text-slate-400">{formatTime(duration)}</span>
          </div>

          <button
            type="button"
            onClick={() => setLoopVideo((prev) => !prev)}
            title="Toggle loop"
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${
              loopVideo
                ? 'border-sky-500/40 bg-sky-500/15 text-sky-300'
                : 'border-slate-700 bg-slate-800 text-slate-400'
            }`}
          >
            <Repeat className="h-3.5 w-3.5" />
            Loop
          </button>
        </div>
      )}
    </div>
  );
}
