export type LandmarkPoint = { x: number; y: number; z: number };
export type Candidate = { index: number; votes: number };

/** Matches the wrist-relative scale normalization used by the model's training extractor. */
export function normalizeHand(points: LandmarkPoint[]): number[] | null {
  if (points.length !== 21 || points.some((point) => !Number.isFinite(point.x) || !Number.isFinite(point.y) || !Number.isFinite(point.z))) return null;
  const wrist = points[0];
  if (!wrist) return null;
  const relative: number[] = [];
  let scale = 0;
  for (const point of points) {
    const x = point.x - wrist.x;
    const y = point.y - wrist.y;
    const z = point.z - wrist.z;
    relative.push(x, y, z);
    scale = Math.max(scale, Math.hypot(x, y, z));
  }
  scale ||= 1;
  return relative.map((value) => Number((value / scale).toFixed(5)));
}

/** One alphabet class as the UI shows it. */
export interface AlphabetLabel {
  id: string;
  ar: string;
  name: string;
}

/**
 * The classifier emits one score per class, so the label table has to follow the
 * model's own class order. `classes.json` ships next to `model.json` and is the
 * only source of truth for that order; the metadata file only supplies the names.
 * Returns null when the two disagree, so callers can fail instead of showing a
 * letter the model did not predict.
 */
export function orderLabelsByClasses(classes: string[], labels: AlphabetLabel[]): AlphabetLabel[] | null {
  if (!Array.isArray(classes) || classes.length === 0 || classes.length !== labels.length) return null;
  const byLetter = new Map(labels.map((label) => [label.ar, label]));
  if (byLetter.size !== labels.length) return null;
  const ordered: AlphabetLabel[] = [];
  for (const letter of classes) {
    const label = typeof letter === "string" ? byLetter.get(letter) : undefined;
    if (!label) return null;
    ordered.push(label);
  }
  return ordered;
}

/** Returns a deterministic argmax, or -1 when the vector is invalid. */
export function argmax(scores: ArrayLike<number>): number {
  if (scores.length === 0) return -1;
  let bestIndex = -1;
  let bestScore = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < scores.length; index += 1) {
    const score = scores[index];
    if (typeof score !== "number" || !Number.isFinite(score)) return -1;
    if (score > bestScore) {
      bestScore = score;
      bestIndex = index;
    }
  }
  return bestIndex;
}

export function averageVectors(vectors: number[][]): number[] | null {
  if (!vectors.length || vectors.some((vector) => vector.length !== vectors[0]?.length)) return null;
  const result = new Array<number>(vectors[0]?.length ?? 0).fill(0);
  for (const vector of vectors) {
    for (let index = 0; index < result.length; index += 1) result[index] += vector[index] ?? 0;
  }
  return result.map((value) => value / vectors.length);
}

/** Require a repeated top class over consecutive rolling windows; this is smoothing, not validation. */
export function advanceCandidate(previous: Candidate | null, nextIndex: number, requiredVotes = 4): { candidate: Candidate | null; confirmed: boolean } {
  if (!Number.isInteger(nextIndex) || nextIndex < 0 || !Number.isInteger(requiredVotes) || requiredVotes < 1) {
    return { candidate: null, confirmed: false };
  }
  const votes = previous?.index === nextIndex ? Math.min(previous.votes + 1, requiredVotes) : 1;
  return { candidate: { index: nextIndex, votes }, confirmed: votes >= requiredVotes };
}

/* ------------------------------------------------------------------------- *
 * Landmark smoothing
 * ------------------------------------------------------------------------- */

export interface OneEuroOptions {
  /** Cutoff frequency (Hz) for slow motion; lower is smoother and laggier. */
  minCutoff?: number;
  /** How much the cutoff opens up with speed; higher tracks fast motion better. */
  beta?: number;
  /** Cutoff frequency (Hz) for the speed estimate itself. */
  dCutoff?: number;
}

const DEFAULT_ONE_EURO: Required<OneEuroOptions> = { minCutoff: 0.9, beta: 0.35, dCutoff: 1 };

function smoothingAlpha(cutoff: number, deltaSeconds: number): number {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / deltaSeconds);
}

/**
 * One Euro filter: heavy smoothing while the hand is still, light smoothing while it moves.
 * Works on a single scalar sampled at irregular intervals.
 */
export class OneEuroFilter {
  private readonly options: Required<OneEuroOptions>;
  private value: number | null = null;
  private speed = 0;
  private lastAt: number | null = null;

  constructor(options: OneEuroOptions = {}) {
    this.options = { ...DEFAULT_ONE_EURO, ...options };
  }

  reset(): void {
    this.value = null;
    this.speed = 0;
    this.lastAt = null;
  }

  filter(value: number, timestampMs: number): number {
    if (!Number.isFinite(value)) return this.value ?? 0;
    if (this.value === null || this.lastAt === null) {
      this.value = value;
      this.lastAt = timestampMs;
      this.speed = 0;
      return value;
    }
    const deltaSeconds = Math.max((timestampMs - this.lastAt) / 1000, 1 / 120);
    this.lastAt = timestampMs;

    const rawSpeed = (value - this.value) / deltaSeconds;
    const speedAlpha = smoothingAlpha(this.options.dCutoff, deltaSeconds);
    this.speed = speedAlpha * rawSpeed + (1 - speedAlpha) * this.speed;

    const cutoff = this.options.minCutoff + this.options.beta * Math.abs(this.speed);
    const alpha = smoothingAlpha(cutoff, deltaSeconds);
    this.value = alpha * value + (1 - alpha) * this.value;
    return this.value;
  }
}

/** One Euro smoothing applied to all 21 landmarks (63 scalars) of a single hand. */
export class HandSmoother {
  private readonly filters: OneEuroFilter[];

  constructor(options: OneEuroOptions = {}) {
    this.filters = Array.from({ length: 63 }, () => new OneEuroFilter(options));
  }

  reset(): void {
    for (const filter of this.filters) filter.reset();
  }

  filter(points: LandmarkPoint[], timestampMs: number): LandmarkPoint[] {
    if (points.length !== 21) return points;
    return points.map((point, index) => {
      const base = index * 3;
      return {
        x: this.filters[base]!.filter(point.x, timestampMs),
        y: this.filters[base + 1]!.filter(point.y, timestampMs),
        z: this.filters[base + 2]!.filter(point.z, timestampMs),
      };
    });
  }
}

/** Largest width/height of the hand box in normalized frame coordinates (0..1). */
export function handSpan(points: LandmarkPoint[]): number {
  if (!points.length) return 0;
  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;
  for (const point of points) {
    if (point.x < minX) minX = point.x;
    if (point.x > maxX) maxX = point.x;
    if (point.y < minY) minY = point.y;
    if (point.y > maxY) maxY = point.y;
  }
  return Math.max(maxX - minX, maxY - minY);
}

/* ------------------------------------------------------------------------- *
 * Temporal voting, confidence gate and hold
 * ------------------------------------------------------------------------- */

export interface FramePrediction {
  index: number;
  /** Top softmax score of this frame. Not a calibrated probability. */
  score: number;
  /** Difference between the top two scores; small values mean the frame is ambiguous. */
  margin: number;
  at: number;
}

export interface StabilityConfig {
  /** How far back frames are considered. Must be comfortably longer than holdMs. */
  windowMs: number;
  /** Minimum number of frames before a decision is attempted. */
  minFrames: number;
  /** Share of the window that must agree on one label. */
  minVoteShare: number;
  /** Minimum mean top score for the winning label. */
  minScore: number;
  /** Minimum mean top-2 gap for the winning label. */
  minMargin: number;
  /** How long one label must hold before it is accepted. */
  holdMs: number;
}

export const DEFAULT_STABILITY_CONFIG: StabilityConfig = {
  windowMs: 700,
  minFrames: 6,
  minVoteShare: 0.65,
  minScore: 0.55,
  minMargin: 0.15,
  holdMs: 600,
};

/**
 * Slow devices analyse fewer frames per second, so the voting window has to grow
 * with the measured frame cost or the minimum frame count could never be reached.
 */
export function stabilityConfigFor(frameCostMs: number, base: StabilityConfig = DEFAULT_STABILITY_CONFIG): StabilityConfig {
  if (!Number.isFinite(frameCostMs) || frameCostMs <= 0) return base;
  const framesPerWindow = base.windowMs / frameCostMs;
  if (framesPerWindow >= base.minFrames) return base;
  const windowMs = Math.min(3000, Math.round(frameCostMs * (base.minFrames + 2)));
  return { ...base, windowMs: Math.max(base.windowMs, windowMs) };
}

export type StabilityStatus = "collecting" | "low-confidence" | "unstable" | "holding" | "stable";

export interface StabilitySnapshot {
  /** Majority label index, or null when no label is currently trustworthy. */
  index: number | null;
  status: StabilityStatus;
  /** Mean top score of the majority label across the frames that voted for it. */
  confidence: number;
  voteShare: number;
  heldMs: number;
  /** 0..1 hold progress towards acceptance. */
  progress: number;
  frames: number;
}

export function readTopScores(scores: ArrayLike<number>): { index: number; score: number; margin: number } | null {
  if (scores.length === 0) return null;
  let firstIndex = -1;
  let first = Number.NEGATIVE_INFINITY;
  let second = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < scores.length; index += 1) {
    const score = scores[index];
    if (typeof score !== "number" || !Number.isFinite(score)) return null;
    if (score > first) {
      second = first;
      first = score;
      firstIndex = index;
    } else if (score > second) {
      second = score;
    }
  }
  if (firstIndex < 0) return null;
  return { index: firstIndex, score: first, margin: second === Number.NEGATIVE_INFINITY ? first : first - second };
}

/** Append a prediction and drop frames older than the window. */
export function pushPrediction(frames: FramePrediction[], prediction: FramePrediction, windowMs: number): FramePrediction[] {
  const next = [...frames, prediction].filter((frame) => prediction.at - frame.at <= windowMs);
  return next;
}

function emptySnapshot(frames: number): StabilitySnapshot {
  return { index: null, status: "collecting", confidence: 0, voteShare: 0, heldMs: 0, progress: 0, frames };
}

/**
 * Majority vote over the recent frames, gated by per-frame confidence and by the
 * top-2 margin, then require the winning label to hold continuously for holdMs.
 */
export function evaluateStability(
  frames: FramePrediction[],
  now: number,
  config: StabilityConfig = DEFAULT_STABILITY_CONFIG,
): StabilitySnapshot {
  const recent = frames.filter((frame) => now - frame.at <= config.windowMs);
  if (recent.length === 0) return emptySnapshot(0);
  if (recent.length < config.minFrames) {
    return { ...emptySnapshot(recent.length), progress: recent.length / config.minFrames };
  }

  const gated = recent.filter((frame) => frame.score >= config.minScore && frame.margin >= config.minMargin);
  if (gated.length === 0) {
    return { ...emptySnapshot(recent.length), status: "low-confidence" };
  }

  const tally = new Map<number, number>();
  for (const frame of gated) tally.set(frame.index, (tally.get(frame.index) ?? 0) + 1);
  let bestIndex = -1;
  let bestVotes = 0;
  for (const [index, votes] of tally) {
    if (votes > bestVotes) {
      bestVotes = votes;
      bestIndex = index;
    }
  }

  const supporting = gated.filter((frame) => frame.index === bestIndex);
  const confidence = supporting.reduce((sum, frame) => sum + frame.score, 0) / supporting.length;
  const voteShare = bestVotes / recent.length;

  if (voteShare < config.minVoteShare || confidence < config.minScore) {
    return {
      index: bestIndex,
      status: confidence < config.minScore ? "low-confidence" : "unstable",
      confidence,
      voteShare,
      heldMs: 0,
      progress: 0,
      frames: recent.length,
    };
  }

  // Continuous run of the winning label ending at the newest frame. Ambiguous
  // frames are tolerated as "no evidence"; a confident different label breaks it.
  let runStart = now;
  for (let cursor = recent.length - 1; cursor >= 0; cursor -= 1) {
    const frame = recent[cursor]!;
    const ambiguous = frame.score < config.minScore || frame.margin < config.minMargin;
    if (ambiguous) continue;
    if (frame.index !== bestIndex) break;
    runStart = frame.at;
  }
  const heldMs = Math.max(0, now - runStart);
  const progress = Math.min(1, heldMs / config.holdMs);

  return {
    index: bestIndex,
    status: heldMs >= config.holdMs ? "stable" : "holding",
    confidence,
    voteShare,
    heldMs,
    progress,
    frames: recent.length,
  };
}
