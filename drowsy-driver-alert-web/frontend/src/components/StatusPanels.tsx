import { Activity, AlertCircle, CheckCircle2, Eye, Gauge, Smile } from 'lucide-react';
import type { PredictResponse, RegionPrediction, ThresholdConfig } from '../types';

interface StatusPanelsProps {
  latest: PredictResponse | null;
  config: ThresholdConfig | null;
  isMonitoring: boolean;
}

function PredictionCard({
  title,
  prediction,
  alertLabel,
}: {
  title: string;
  prediction: RegionPrediction | null;
  alertLabel: string;
}) {
  const isAlert = prediction?.label === alertLabel;
  const pct = prediction ? Math.round(prediction.confidence * 100) : 0;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-slate-400">{title}</span>
        {prediction ? (
          <span
            className={`rounded-md px-2 py-0.5 text-xs font-semibold uppercase ${
              isAlert
                ? 'bg-red-500/20 text-red-300 ring-1 ring-red-500/30'
                : 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
            }`}
          >
            {prediction.label}
          </span>
        ) : (
          <span className="text-xs text-slate-600">—</span>
        )}
      </div>
      <div className="mt-2.5 flex items-center justify-between text-xs">
        <span className="text-slate-500">Confidence</span>
        <span className="font-mono font-semibold text-slate-200">
          {prediction ? `${pct}%` : '—'}
        </span>
      </div>
      <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full ${
            isAlert ? 'bg-red-500' : 'bg-sky-400'
          }`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export function StatusPanels({ latest, config, isMonitoring }: StatusPanelsProps) {
  const temporal = latest?.temporal;
  const status = temporal?.drowsiness_status ?? 'Normal';

  const statusStyles = {
    Normal: {
      badge: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
      icon: CheckCircle2,
      text: 'Driver Alert & Attentive',
    },
    Warning: {
      badge: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
      icon: AlertCircle,
      text: 'Early Fatigue Indicators',
    },
    Drowsy: {
      badge: 'bg-red-500/20 text-red-300 border-red-500/60',
      icon: AlertCircle,
      text: 'Drowsiness Detected — Alarm Active',
    },
  }[status];

  const StatusIcon = statusStyles.icon;
  const eyeThreshold = config?.eye_closure_threshold_sec ?? 1.5;
  const yawnThreshold = config?.yawn_frequency_threshold ?? 3;
  const yawnWindow = temporal?.yawn_window_sec ?? config?.yawn_window_sec ?? 60;

  const eyeDuration = temporal?.eye_closure_duration_sec ?? 0;
  const eyeRatio = Math.min(100, Math.round((eyeDuration / eyeThreshold) * 100));

  const yawnCount = temporal?.yawn_count ?? 0;
  const yawnRatio = Math.min(100, Math.round((yawnCount / yawnThreshold) * 100));

  return (
    <div className="flex flex-col gap-4">
      {/* Drowsiness Monitoring */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-sky-400" />
            <h2 className="text-sm font-semibold text-slate-100">Drowsiness Monitoring</h2>
          </div>
          {latest && isMonitoring && (
            <span className="font-mono text-xs text-slate-400">
              {latest.inference_time_ms.toFixed(0)} ms
            </span>
          )}
        </div>

        <div
          className={`mt-4 flex items-center gap-3 rounded-xl border px-4 py-3 ${statusStyles.badge}`}
        >
          <StatusIcon className="h-6 w-6 shrink-0" />
          <div>
            <p className="text-base font-bold leading-tight">{status}</p>
            <p className="text-xs opacity-85">{statusStyles.text}</p>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          {/* Eye Closure Duration */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span className="flex items-center gap-1.5">
                <Eye className="h-3.5 w-3.5 text-sky-400" />
                Eye Closure Duration
              </span>
              <span className="font-mono text-slate-500">limit {eyeThreshold.toFixed(1)}s</span>
            </div>
            <p className="mt-2 font-mono text-2xl font-bold text-slate-100">
              {eyeDuration.toFixed(2)}s
            </p>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full ${
                  temporal?.prolonged_eye_closure ? 'bg-red-500' : 'bg-sky-400'
                }`}
                style={{ width: `${eyeRatio}%` }}
              />
            </div>
          </div>

          {/* Yawn Count */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span className="flex items-center gap-1.5">
                <Smile className="h-3.5 w-3.5 text-violet-400" />
                Yawns ({Math.round(yawnWindow)}s window)
              </span>
              <span className="font-mono text-slate-500">limit {yawnThreshold}</span>
            </div>
            <p className="mt-2 font-mono text-2xl font-bold text-slate-100">
              {yawnCount}
              {temporal?.is_yawning && (
                <span className="ml-2 rounded bg-violet-500/20 px-1.5 py-0.5 text-xs font-medium text-violet-300">
                  Yawning
                </span>
              )}
            </p>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full ${
                  temporal?.frequent_yawning ? 'bg-red-500' : 'bg-violet-400'
                }`}
                style={{ width: `${yawnRatio}%` }}
              />
            </div>
          </div>
        </div>
      </section>

      {/* Live Classification */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5">
        <div className="flex items-center gap-2">
          <Gauge className="h-4 w-4 text-sky-400" />
          <h2 className="text-sm font-semibold text-slate-100">Live Model Predictions</h2>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <PredictionCard
            title="Left Eye"
            prediction={latest?.left_eye ?? null}
            alertLabel="sleepy"
          />
          <PredictionCard
            title="Right Eye"
            prediction={latest?.right_eye ?? null}
            alertLabel="sleepy"
          />
          <PredictionCard
            title="Mouth"
            prediction={latest?.mouth ?? null}
            alertLabel="yawn"
          />
        </div>
      </section>
    </div>
  );
}
