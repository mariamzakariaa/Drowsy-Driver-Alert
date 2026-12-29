import { useRef, useState } from 'react';
import { Camera, Film, Play, RotateCcw, Settings2, Square, Upload, Volume2, VolumeX } from 'lucide-react';
import type { ThresholdConfig } from '../types';

export type InputSourceMode = 'webcam' | 'video';

interface ControlsPanelProps {
  sourceMode: InputSourceMode;
  videoFileName: string | null;
  isMonitoring: boolean;
  muted: boolean;
  fps: number;
  config: ThresholdConfig | null;
  onChangeSourceMode: (mode: InputSourceMode) => void;
  onSelectVideoFile: (file: File) => void;
  onStart: () => void;
  onStop: () => void;
  onToggleMute: () => void;
  onReset: () => void;
  onChangeFps: (fps: number) => void;
  onUpdateConfig: (patch: Partial<ThresholdConfig>) => Promise<void>;
}

export function ControlsPanel({
  sourceMode,
  videoFileName,
  isMonitoring,
  muted,
  fps,
  config,
  onChangeSourceMode,
  onSelectVideoFile,
  onStart,
  onStop,
  onToggleMute,
  onReset,
  onChangeFps,
  onUpdateConfig,
}: ControlsPanelProps) {
  const [showSettings, setShowSettings] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const canStart = sourceMode === 'webcam' || Boolean(videoFileName);

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Source Mode Switcher */}
          <div className="inline-flex rounded-xl border border-slate-700 bg-slate-950 p-1">
            <button
              type="button"
              onClick={() => onChangeSourceMode('webcam')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                sourceMode === 'webcam'
                  ? 'bg-sky-500 text-slate-950'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <Camera className="h-3.5 w-3.5" />
              Webcam
            </button>
            <button
              type="button"
              onClick={() => onChangeSourceMode('video')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                sourceMode === 'video'
                  ? 'bg-sky-500 text-slate-950'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <Film className="h-3.5 w-3.5" />
              Video File
            </button>
          </div>

          {sourceMode === 'video' && (
            <>
              <input
                ref={fileInputRef}
                type="file"
                accept="video/*"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) onSelectVideoFile(file);
                }}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800 px-3.5 py-2.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 cursor-pointer"
              >
                <Upload className="h-3.5 w-3.5" />
                {videoFileName ? videoFileName : 'Choose Video'}
              </button>
            </>
          )}

          {!isMonitoring ? (
            <button
              type="button"
              disabled={!canStart}
              onClick={onStart}
              className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-45 cursor-pointer"
            >
              <Play className="h-4 w-4 fill-current" />
              Start Monitoring
            </button>
          ) : (
            <button
              type="button"
              onClick={onStop}
              className="inline-flex items-center gap-2 rounded-xl bg-red-500 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-red-400 cursor-pointer"
            >
              <Square className="h-4 w-4 fill-current" />
              Stop Monitoring
            </button>
          )}

          <button
            type="button"
            onClick={onToggleMute}
            className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2.5 text-sm font-medium transition cursor-pointer ${
              muted
                ? 'border-amber-500/40 bg-amber-500/15 text-amber-300 hover:bg-amber-500/25'
                : 'border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700'
            }`}
          >
            {muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
            {muted ? 'Unmute Alarm' : 'Mute Alarm'}
          </button>

          <button
            type="button"
            onClick={onReset}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800 px-4 py-2.5 text-sm font-medium text-slate-200 transition hover:bg-slate-700 cursor-pointer"
          >
            <RotateCcw className="h-4 w-4" />
            Reset Stats
          </button>
        </div>

        <div className="flex items-center gap-4">
          <label className="flex items-center gap-2 text-xs text-slate-300">
            <span>Capture Rate:</span>
            <select
              value={fps}
              onChange={(e) => onChangeFps(Number(e.target.value))}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-slate-100"
            >
              <option value={4}>4 FPS</option>
              <option value={6}>6 FPS</option>
              <option value={10}>10 FPS</option>
              <option value={12}>12 FPS</option>
              <option value={15}>15 FPS</option>
            </select>
          </label>

          <button
            type="button"
            onClick={() => setShowSettings((prev) => !prev)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-700 cursor-pointer"
          >
            <Settings2 className="h-3.5 w-3.5" />
            Thresholds
          </button>
        </div>
      </div>

      {showSettings && config && (
        <div className="mt-4 grid grid-cols-1 gap-4 border-t border-slate-800 pt-4 sm:grid-cols-3">
          <label className="flex flex-col gap-1 text-xs text-slate-400">
            <span>Eye Closure Threshold (sec)</span>
            <input
              type="number"
              step="0.1"
              min="0.3"
              max="10"
              value={config.eye_closure_threshold_sec}
              onChange={(e) =>
                void onUpdateConfig({ eye_closure_threshold_sec: Number(e.target.value) })
              }
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-sm text-slate-100"
            />
          </label>

          <label className="flex flex-col gap-1 text-xs text-slate-400">
            <span>Yawn Frequency Threshold</span>
            <input
              type="number"
              step="1"
              min="1"
              max="15"
              value={config.yawn_frequency_threshold}
              onChange={(e) =>
                void onUpdateConfig({ yawn_frequency_threshold: Number(e.target.value) })
              }
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-sm text-slate-100"
            />
          </label>

          <label className="flex flex-col gap-1 text-xs text-slate-400">
            <span>Yawn Window (sec)</span>
            <input
              type="number"
              step="5"
              min="10"
              max="300"
              value={config.yawn_window_sec}
              onChange={(e) =>
                void onUpdateConfig({ yawn_window_sec: Number(e.target.value) })
              }
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-sm text-slate-100"
            />
          </label>
        </div>
      )}
    </section>
  );
}
