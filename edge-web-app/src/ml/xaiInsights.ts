import { ENGAGEMENT_CONFIG } from "./engagementEngine";
import type { TimelineSample } from "./types";

const formatSecondsPl = (ms: number): string =>
  `${(ms / 1000).toFixed(1).replace(".", ",")} s`;

const formatEmotionClause = (sample: TimelineSample): string => {
  if (!sample.dominantEmotion) return "brak sklasyfikowanej emocji";
  const probPct =
    sample.dominantEmotionProb !== null
      ? ` (${Math.round(sample.dominantEmotionProb * 100)}%)`
      : "";
  return `dominuje emocja „${sample.dominantEmotion.pl}”${probPct}`;
};

/**
 * Generate a concise, natural Polish explanation describing why the system
 * produced the current engagement score and status.
 */
export const generateXaiInsight = (sample: TimelineSample): string => {
  if (sample.activeEvent === "face_lost" || sample.status === "Brak twarzy") {
    if (sample.faceMissingDurationMs > ENGAGEMENT_CONFIG.faceLossGraceMs) {
      return `Brak twarzy w kadrze przez ${formatSecondsPl(sample.faceMissingDurationMs)} (próg 2,0 s) — zaangażowanie zostało wyzerowane.`;
    }
    return "Brak wykrytej twarzy w kadrze — oczekiwanie na powrót uczestnika.";
  }

  if (
    sample.activeEvent === "fatigue" ||
    sample.eyesClosedDurationMs >= ENGAGEMENT_CONFIG.eyes.graceDurationMs
  ) {
    return `Oznaki zmęczenia — oczy pozostają zamknięte przez ${formatSecondsPl(sample.eyesClosedDurationMs)} (próg 1,2 s).`;
  }

  if (sample.activeEvent === "distraction" && sample.headPose !== null) {
    const absYaw = Math.abs(sample.headPose.yaw);
    const absPitch = Math.abs(sample.headPose.pitch);
    const yawLimit = ENGAGEMENT_CONFIG.pose.yawFullDeg;
    const pitchLimit = ENGAGEMENT_CONFIG.pose.pitchFullDeg;

    if (absYaw > yawLimit && absPitch > pitchLimit) {
      return `Odwrócenie wzroku — odchylenie głowy (Yaw ${Math.round(absYaw)}° > próg ${yawLimit}°, Pitch ${Math.round(absPitch)}° > próg ${pitchLimit}°).`;
    }
    if (absYaw > yawLimit) {
      return `Odwrócenie wzroku — obrót głowy (Yaw ${Math.round(absYaw)}° > próg ${yawLimit}°).`;
    }
    return `Odwrócenie wzroku — pochylenie głowy (Pitch ${Math.round(absPitch)}° > próg ${pitchLimit}°).`;
  }

  const emotionClause = formatEmotionClause(sample);
  if (sample.status === "Wysokie") {
    return `Stabilna koncentracja — ${emotionClause} przy prawidłowej postawie głowy.`;
  }
  if (sample.status === "Średnie") {
    return `Umiarkowane zaangażowanie — ${emotionClause}; postawa głowy i oczy pozostają w normie.`;
  }
  return `Obniżone zaangażowanie — ${emotionClause} mimo utrzymania wzroku w stronę ekranu.`;
};
