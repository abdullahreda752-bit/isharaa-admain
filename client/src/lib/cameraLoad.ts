/**
 * Camera load budget shared by both camera pages.
 *
 * A mid-range phone keeps the page responsive when the landmarker + classifier run
 * at most ~14 times a second, so the analysis interval never drops below
 * `ANALYSIS_MIN_INTERVAL_MS` (72 ms ≈ 14 fps) and grows when a frame costs more than
 * that. When even the slowest cadence stays expensive, the capture resolution steps
 * down instead of the UI stalling.
 */
export const ANALYSIS_MIN_INTERVAL_MS = 72;

/** Capture resolutions, widest first. The last entry is the floor. */
export const CAPTURE_STEPS = [
  { width: 640, height: 480 },
  { width: 480, height: 360 },
  { width: 320, height: 240 },
] as const;

/** How long one analysis may take before the next one is pushed further out. */
export const FRAME_COST_BUDGET_MS = 45;

export function analysisIntervalMs(frameCostMs: number, base: number = ANALYSIS_MIN_INTERVAL_MS): number {
  if (!Number.isFinite(frameCostMs) || frameCostMs <= 0) return base;
  return Math.min(1500, Math.max(base, Math.round(frameCostMs * 2.2)));
}

/**
 * Next capture step for the measured average frame cost. Stays put while the cost
 * fits the budget, steps one resolution down when it does not, never past the floor.
 */
export function nextCaptureStep(currentStep: number, averageCostMs: number, budgetMs: number = FRAME_COST_BUDGET_MS): number {
  const step = Math.min(CAPTURE_STEPS.length - 1, Math.max(0, Math.round(currentStep)));
  if (!Number.isFinite(averageCostMs) || averageCostMs <= budgetMs) return step;
  return Math.min(CAPTURE_STEPS.length - 1, step + 1);
}
