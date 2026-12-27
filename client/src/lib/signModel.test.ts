import { describe, expect, it } from "vitest";
import {
  advanceCandidate,
  argmax,
  averageVectors,
  DEFAULT_STABILITY_CONFIG,
  evaluateStability,
  HandSmoother,
  handSpan,
  normalizeHand,
  OneEuroFilter,
  pushPrediction,
  readTopScores,
  stabilityConfigFor,
  type FramePrediction,
} from "./signModel";

const hand = Array.from({ length: 21 }, (_, index) => ({ x: index / 20, y: index / 40, z: index / 80 }));

function frame(index: number, at: number, score = 0.9, margin = 0.6): FramePrediction {
  return { index, at, score, margin };
}

describe("model input preprocessing", () => {
  it("produces 63 finite wrist-relative features with a stable scale", () => {
    const features = normalizeHand(hand);
    expect(features).toHaveLength(63);
    expect(features?.slice(0, 3)).toEqual([0, 0, 0]);
    expect(features?.every(Number.isFinite)).toBe(true);
  });

  it("rejects a malformed hand frame", () => {
    expect(normalizeHand(hand.slice(1))).toBeNull();
    expect(normalizeHand(hand.map((point, index) => index === 3 ? { ...point, z: NaN } : point))).toBeNull();
  });

  it("chooses the highest score deterministically and averages output windows", () => {
    expect(argmax([0.1, 0.7, 0.2])).toBe(1);
    expect(argmax([0.5, 0.5])).toBe(0);
    expect(argmax([0.2, Number.NaN])).toBe(-1);
    expect(averageVectors([[0.2, 0.8], [0.6, 0.4]])).toEqual([0.4, 0.6000000000000001]);
    expect(averageVectors([[1], [1, 2]])).toBeNull();
  });

  it("requires stable rolling windows before confirming a label", () => {
    let state = advanceCandidate(null, 3, 4);
    expect(state.confirmed).toBe(false);
    state = advanceCandidate(state.candidate, 3, 4);
    state = advanceCandidate(state.candidate, 3, 4);
    expect(state.confirmed).toBe(false);
    state = advanceCandidate(state.candidate, 3, 4);
    expect(state.confirmed).toBe(true);
    expect(advanceCandidate(state.candidate, 2, 4)).toEqual({ candidate: { index: 2, votes: 1 }, confirmed: false });
  });
});

describe("one euro smoothing", () => {
  it("keeps a still value still and follows a step without overshooting it", () => {
    const filter = new OneEuroFilter();
    for (let at = 0; at <= 500; at += 50) expect(filter.filter(0.4, at)).toBeCloseTo(0.4, 6);
    let value = filter.filter(0.6, 550);
    expect(value).toBeGreaterThan(0.4);
    expect(value).toBeLessThan(0.6);
    for (let at = 600; at <= 2000; at += 50) value = filter.filter(0.6, at);
    expect(value).toBeCloseTo(0.6, 2);
  });

  it("reduces jitter on a held hand", () => {
    const noisy = Array.from({ length: 60 }, (_, index) => 0.5 + (index % 2 === 0 ? 0.01 : -0.01));
    const rawSpread = Math.max(...noisy.slice(30)) - Math.min(...noisy.slice(30));
    const filter = new OneEuroFilter();
    const filtered = noisy.map((value, index) => filter.filter(value, index * 50));
    const filteredSpread = Math.max(...filtered.slice(30)) - Math.min(...filtered.slice(30));
    expect(filteredSpread).toBeLessThan(rawSpread / 2);
  });

  it("resets back to the first sample", () => {
    const filter = new OneEuroFilter();
    filter.filter(0.2, 0);
    filter.filter(0.9, 50);
    filter.reset();
    expect(filter.filter(0.1, 100)).toBeCloseTo(0.1, 6);
  });

  it("smooths every landmark of a hand and keeps the shape", () => {
    const smoother = new HandSmoother();
    const first = smoother.filter(hand, 0);
    const second = smoother.filter(hand.map((point) => ({ ...point, x: point.x + 0.01 })), 50);
    expect(second).toHaveLength(21);
    expect(second.every((point) => Number.isFinite(point.x) && Number.isFinite(point.y) && Number.isFinite(point.z))).toBe(true);
    expect(second[10]!.x).toBeGreaterThan(first[10]!.x);
    expect(second[10]!.x).toBeLessThan(hand[10]!.x + 0.01);
  });

  it("measures how much of the frame the hand covers", () => {
    expect(handSpan(hand)).toBeCloseTo(1, 5);
    expect(handSpan(hand.map((point) => ({ ...point, x: point.x / 10, y: point.y / 10 })))).toBeCloseTo(0.1, 5);
    expect(handSpan([])).toBe(0);
  });
});

describe("confidence gate and temporal voting", () => {
  it("reads the top class and the gap to the runner-up", () => {
    expect(readTopScores([0.1, 0.75, 0.15])).toMatchObject({ index: 1, score: 0.75 });
    expect(readTopScores([0.1, 0.75, 0.15])!.margin).toBeCloseTo(0.6, 6);
    expect(readTopScores([0.5, 0.5])).toMatchObject({ index: 0, margin: 0 });
    expect(readTopScores([0.2, Number.NaN])).toBeNull();
    expect(readTopScores([])).toBeNull();
  });

  it("keeps only the frames inside the window", () => {
    let frames: FramePrediction[] = [];
    for (let at = 0; at <= 1000; at += 50) frames = pushPrediction(frames, frame(0, at), 300);
    expect(frames.length).toBe(7);
    expect(frames[0]!.at).toBe(700);
  });

  it("waits for enough frames before deciding", () => {
    const frames = [frame(2, 0), frame(2, 50), frame(2, 100)];
    expect(evaluateStability(frames, 100)).toMatchObject({ index: null, status: "collecting", frames: 3 });
  });

  it("rejects frames whose scores are not confident enough", () => {
    const frames = Array.from({ length: 10 }, (_, index) => frame(index % 2, index * 50, 0.35, 0.05));
    const snapshot = evaluateStability(frames, 450);
    expect(snapshot).toMatchObject({ index: null, status: "low-confidence" });
  });

  it("rejects a window where no label reaches the vote share", () => {
    const frames = Array.from({ length: 10 }, (_, index) => frame(index % 3, index * 50));
    const snapshot = evaluateStability(frames, 450);
    expect(snapshot.status).toBe("unstable");
    expect(snapshot.index).toBe(0);
    expect(snapshot.progress).toBe(0);
  });

  it("requires the label to hold for the configured time", () => {
    const hold = DEFAULT_STABILITY_CONFIG.holdMs;
    const frames = Array.from({ length: Math.ceil((hold + 150) / 50) }, (_, index) => frame(4, index * 50));
    expect(evaluateStability(frames, 200)).toMatchObject({ status: "holding", index: 4 });
    const early = evaluateStability(frames, hold - 100);
    expect(early.status).toBe("holding");
    expect(early.progress).toBeLessThan(1);
    expect(evaluateStability(frames, hold + 50)).toMatchObject({ status: "stable", index: 4 });
  });

  it("starts the hold again when the label changes", () => {
    const frames = [
      ...Array.from({ length: 8 }, (_, index) => frame(4, index * 50)),
      ...Array.from({ length: 4 }, (_, index) => frame(9, 400 + index * 50)),
    ];
    const snapshot = evaluateStability(frames, 550);
    expect(snapshot.status).not.toBe("stable");
    expect(snapshot.index).toBe(4);
  });

  it("tolerates ambiguous frames inside a hold but not a confident different label", () => {
    const hold = DEFAULT_STABILITY_CONFIG.holdMs;
    const frames = [
      ...Array.from({ length: 8 }, (_, index) => frame(4, index * 50)),
      frame(4, 400, 0.3, 0.02),
      ...Array.from({ length: Math.ceil(hold / 50) }, (_, index) => frame(4, 450 + index * 50)),
    ];
    expect(evaluateStability(frames, hold + 200)).toMatchObject({ status: "stable", index: 4 });
  });

  it("never confirms on an empty window", () => {
    expect(evaluateStability([], 1000)).toMatchObject({ index: null, status: "collecting", progress: 0 });
  });

  it("grows the voting window on slow devices so the minimum frame count is reachable", () => {
    expect(stabilityConfigFor(20)).toBe(DEFAULT_STABILITY_CONFIG);
    expect(stabilityConfigFor(80)).toBe(DEFAULT_STABILITY_CONFIG);
    const slow = stabilityConfigFor(200);
    expect(slow.windowMs).toBeGreaterThanOrEqual(DEFAULT_STABILITY_CONFIG.minFrames * 200);
    expect(slow.windowMs).toBeLessThanOrEqual(3000);
    expect(slow.holdMs).toBe(DEFAULT_STABILITY_CONFIG.holdMs);
    expect(stabilityConfigFor(0)).toBe(DEFAULT_STABILITY_CONFIG);
    expect(stabilityConfigFor(Number.NaN)).toBe(DEFAULT_STABILITY_CONFIG);
  });

  it("keeps the default window longer than the hold time", () => {
    expect(DEFAULT_STABILITY_CONFIG.windowMs).toBeGreaterThan(DEFAULT_STABILITY_CONFIG.holdMs);
  });
});
