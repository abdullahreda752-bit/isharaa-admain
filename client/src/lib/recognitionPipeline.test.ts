import { describe, expect, it } from "vitest";
import labelsJson from "@/data/ishara-arabic31.json";
import {
  acceptStableLetter,
  commitIdleWord,
  createAlphabetComposerState,
  observeStableLetter,
  type AlphabetComposerState,
} from "./alphabetComposer";
import {
  DEFAULT_STABILITY_CONFIG,
  evaluateStability,
  HandSmoother,
  normalizeHand,
  pushPrediction,
  readTopScores,
  type FramePrediction,
  type LandmarkPoint,
} from "./signModel";

/**
 * End-to-end check of the live pipeline on a recorded-style landmark sequence:
 * jittered 21-point hands -> One Euro smoothing -> 63 features -> classifier ->
 * confidence gate -> temporal voting -> hold -> composer. No camera needed.
 *
 * The classifier here is a deterministic stand-in: it scores a frame by its
 * distance to the prototype landmarks of each of the 31 classes, which is enough
 * to prove the pipeline emits each letter once, in order, and rejects frames
 * that are far from every class (the same situation as an unsupported gesture).
 */
const LABELS = labelsJson as Array<{ id: string; ar: string; name: string }>;
const FRAME_MS = 50;
const CLASS_COUNT = LABELS.length;
const NEUTRAL_POSE = "neutral";

const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];

const BASE_HAND: LandmarkPoint[] = (() => {
  const points: LandmarkPoint[] = [{ x: 0.5, y: 0.82, z: 0 }];
  FINGERS.forEach((finger, fingerIndex) => {
    finger.forEach((_, jointIndex) => {
      points.push({ x: 0.5 + (fingerIndex - 2) * 0.075, y: 0.78 - jointIndex * 0.055, z: 0 });
    });
  });
  return points;
})();

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function poseFor(classIndex: number): LandmarkPoint[] {
  const random = mulberry32(classIndex * 7919 + 13);
  return BASE_HAND.map((point) => {
    const spread = 0.16;
    return {
      x: point.x + (random() - 0.5) * spread,
      y: point.y + (random() - 0.5) * spread,
      z: (random() - 0.5) * spread,
    };
  });
}

const PROTOTYPES = Array.from({ length: CLASS_COUNT }, (_, index) => normalizeHand(poseFor(index))!);
const NEUTRAL_FEATURES = normalizeHand(BASE_HAND)!;

function distance(left: number[], right: number[]): number {
  let sum = 0;
  for (let index = 0; index < left.length; index += 1) {
    const delta = (left[index] ?? 0) - (right[index] ?? 0);
    sum += delta * delta;
  }
  return Math.sqrt(sum);
}

/** Gaussian-kernel classifier over class prototypes; low scores when far from all of them. */
function classify(features: number[]): number[] {
  const temperature = 0.06;
  const raw = PROTOTYPES.map((prototype) => Math.exp(-((distance(features, prototype) / temperature) ** 2)));
  const neutral = Math.exp(-((distance(features, NEUTRAL_FEATURES) / temperature) ** 2));
  const total = raw.reduce((sum, value) => sum + value, 0) + neutral;
  return raw.map((value) => value / total);
}

type Step = { pose: LandmarkPoint[] | null; frames: number };

interface SessionResult {
  accepted: string[];
  composer: AlphabetComposerState;
  lastAt: number;
}

function runSession(script: Step[], seed = 1): SessionResult {
  const random = mulberry32(seed);
  const smoother = new HandSmoother();
  let frames: FramePrediction[] = [];
  let composer = createAlphabetComposerState();
  const accepted: string[] = [];
  let at = 0;

  for (const step of script) {
    for (let frameIndex = 0; frameIndex < step.frames; frameIndex += 1) {
      at += FRAME_MS;
      if (!step.pose) {
        frames = [];
        smoother.reset();
        composer = observeStableLetter(composer, null, at);
        continue;
      }
      const jittered = step.pose.map((point) => ({
        x: point.x + (random() - 0.5) * 0.004,
        y: point.y + (random() - 0.5) * 0.004,
        z: point.z + (random() - 0.5) * 0.004,
      }));
      const smoothed = smoother.filter(jittered, at);
      const features = normalizeHand(smoothed);
      if (!features) continue;
      const top = readTopScores(classify(features));
      if (!top) continue;
      frames = pushPrediction(frames, { ...top, at }, DEFAULT_STABILITY_CONFIG.windowMs);
      const snapshot = evaluateStability(frames, at, DEFAULT_STABILITY_CONFIG);
      const label = snapshot.index !== null ? LABELS[snapshot.index]?.ar ?? null : null;
      composer = observeStableLetter(composer, label, at);
      if (snapshot.status !== "stable" || !label) continue;
      const update = acceptStableLetter(composer, label, at);
      composer = update.state;
      if (update.accepted) accepted.push(label);
    }
  }
  return { accepted, composer, lastAt: at };
}

const HOLD_FRAMES = 26;
const GAP_FRAMES = 6;
const LONG_GAP_FRAMES = 12;

function letterStep(letter: string, frames = HOLD_FRAMES): Step {
  const index = LABELS.findIndex((label) => label.ar === letter);
  if (index < 0) throw new Error(`Unknown letter ${letter}`);
  return { pose: poseFor(index), frames };
}

describe("live recognition pipeline", () => {
  it("spells a word from a landmark sequence, once per letter and in order", () => {
    const spelling = ["ع", "ب", "د", "ا", "ل", "ل", "ه"];
    const script: Step[] = [{ pose: null, frames: GAP_FRAMES }];
    spelling.forEach((letter, index) => {
      script.push(letterStep(letter));
      script.push({ pose: null, frames: index + 1 === spelling.length ? 0 : GAP_FRAMES });
      if (index === 4) script.push({ pose: null, frames: LONG_GAP_FRAMES });
    });
    const result = runSession(script);
    expect(result.accepted).toEqual(spelling);

    const committed = commitIdleWord(result.composer, result.lastAt + 3000);
    expect(committed.words).toEqual(["عبدالله"]);
  });

  it("accepts a held letter exactly once", () => {
    const result = runSession([letterStep("ب", 100)]);
    expect(result.accepted).toEqual(["ب"]);
  });

  it("produces no letter from a hand that matches no class", () => {
    const result = runSession([{ pose: BASE_HAND, frames: 60 }]);
    expect(result.accepted).toEqual([]);
    expect(result.composer.currentWord).toBe("");
  });

  it("survives a burst of unreadable frames inside a hold", () => {
    const letter = letterStep("س", 20);
    const script: Step[] = [
      letter,
      { pose: BASE_HAND, frames: 2 },
      letter,
      { pose: BASE_HAND, frames: 2 },
      letter,
    ];
    const result = runSession(script);
    expect(result.accepted).toEqual(["س"]);
  });

  it("requires a real gap before repeating the same letter", () => {
    const withoutGap = runSession([letterStep("م", 40), letterStep("م", 40)]);
    expect(withoutGap.accepted).toEqual(["م"]);

    const withGap = runSession([
      letterStep("م", 40),
      { pose: null, frames: LONG_GAP_FRAMES },
      letterStep("م", 40),
    ]);
    expect(withGap.accepted).toEqual(["م", "م"]);
  });

  it("keeps the same letter out of the next word when it is still held", () => {
    const result = runSession([letterStep("ن", 60)]);
    const committed = commitIdleWord(result.composer, result.lastAt + 3000);
    expect(committed.words).toEqual(["ن"]);
    const stillHeld = observeStableLetter(committed, "ن", result.lastAt + 3100);
    expect(acceptStableLetter(stillHeld, "ن", result.lastAt + 3100).accepted).toBe(false);
  });
});
