import { useCallback, useEffect, useRef } from 'react';

/**
 * Browser-based Web Audio API alarm.
 * Starts a repeating alert tone only on transition to active+unmuted,
 * avoiding restarting the alarm on every inference frame.
 */
export function useAlarm(alarmActive: boolean, muted: boolean) {
  const audioCtxRef = useRef<AudioContext | null>(null);
  const intervalRef = useRef<number | null>(null);
  const isPlayingRef = useRef(false);

  const ensureContext = useCallback(() => {
    if (!audioCtxRef.current) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (AudioCtx) {
        audioCtxRef.current = new AudioCtx();
      }
    }
    if (audioCtxRef.current && audioCtxRef.current.state === 'suspended') {
      void audioCtxRef.current.resume();
    }
    return audioCtxRef.current;
  }, []);

  const playBeep = useCallback(() => {
    const ctx = ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(880, now);
    osc.frequency.setValueAtTime(660, now + 0.16);

    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.22, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.34);

    osc.connect(gain);
    gain.connect(ctx.destination);

    osc.start(now);
    osc.stop(now + 0.35);
  }, [ensureContext]);

  const stopAlarm = useCallback(() => {
    if (intervalRef.current !== null) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    isPlayingRef.current = false;
  }, []);

  useEffect(() => {
    const shouldPlay = alarmActive && !muted;

    if (shouldPlay && !isPlayingRef.current) {
      isPlayingRef.current = true;
      playBeep();
      intervalRef.current = window.setInterval(playBeep, 550);
    } else if (!shouldPlay && isPlayingRef.current) {
      stopAlarm();
    }
  }, [alarmActive, muted, playBeep, stopAlarm]);

  useEffect(() => {
    return () => {
      stopAlarm();
      if (audioCtxRef.current) {
        void audioCtxRef.current.close();
        audioCtxRef.current = null;
      }
    };
  }, [stopAlarm]);

  const unlockAudio = useCallback(() => {
    ensureContext();
  }, [ensureContext]);

  return { unlockAudio };
}
