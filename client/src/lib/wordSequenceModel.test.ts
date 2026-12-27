import { describe, expect, it } from "vitest";
import {
  averageProbabilities,
  encodeWordFrame,
  flattenWordWindow,
  hasHandInWordFrame,
  mirrorWordFrame,
  mirrorWordWindow,
  buildWordGroups,
  groupProbabilities,
  pushWordFrame,
  WORD_FRAME_VALUES,
  WORD_HAND_VALUES,
  WORD_INPUT_SIZE,
  WORD_WINDOW_FRAMES,
} from "./wordSequenceModel";

// The shape depends on `wristX`, so a normalised slot still tells the two hands apart
// (normalisation removes translation, so identical shapes would look identical).
const hand = (wristX: number): { x: number; y: number; z: number }[] =>
  Array.from({ length: 21 }, (_, index) => ({ x: wristX + index / 100, y: 0.5 + (index / 200) * (1 + wristX), z: index / 500 }));

const frameOf = (...wristXs: number[]) => encodeWordFrame(wristXs.map(hand));

describe("27-word camera feature contract", () => {
  it("encodes zero, one, or two hands into the fixed training frame width", () => {
    const empty = frameOf();
    const one = frameOf(0.4);
    const two = frameOf(0.2, 0.8);

    expect(empty).toHaveLength(WORD_FRAME_VALUES);
    expect(empty.every((value) => value === 0)).toBe(true);
    expect(hasHandInWordFrame(empty)).toBe(false);

    expect(one).toHaveLength(WORD_FRAME_VALUES);
    expect(one[0]).toBe(1);
    expect(one[WORD_HAND_VALUES]).toBe(0);
    expect(one.slice(WORD_HAND_VALUES).every((value) => value === 0)).toBe(true);
    expect(hasHandInWordFrame(one)).toBe(true);

    expect(two[0]).toBe(1);
    expect(two[WORD_HAND_VALUES]).toBe(1);
  });

  it("puts the hand with the smallest raw wrist x in slot 0 whatever order MediaPipe returns", () => {
    const forward = frameOf(0.2, 0.8);
    const reversed = frameOf(0.8, 0.2);
    expect(reversed).toEqual(forward);
    // Slot 0 must be the normalised left hand and slot 1 the right one, whatever the input order.
    expect(forward.slice(0, WORD_HAND_VALUES)).toEqual(frameOf(0.2).slice(0, WORD_HAND_VALUES));
    expect(forward.slice(WORD_HAND_VALUES)).toEqual(frameOf(0.8).slice(0, WORD_HAND_VALUES));
  });

  it("keeps the two leftmost hands when three are detected", () => {
    const three = frameOf(0.6, 0.1, 0.35);
    const two = frameOf(0.1, 0.35);
    expect(three).toEqual(two);
  });

  it("only predicts from a full window of sixteen valid frames", () => {
    const frame = frameOf(0.5);
    expect(flattenWordWindow(Array.from({ length: WORD_WINDOW_FRAMES - 1 }, () => frame))).toBeNull();
    const flat = flattenWordWindow(Array.from({ length: WORD_WINDOW_FRAMES }, () => frame));
    expect(flat).toHaveLength(WORD_INPUT_SIZE);
    expect(WORD_INPUT_SIZE).toBe(WORD_WINDOW_FRAMES * WORD_FRAME_VALUES);
    expect(flattenWordWindow([frame, [...frame, 1], ...Array.from({ length: 15 }, () => frame)])).toBeNull();
  });

  it("slides the rolling window instead of growing it", () => {
    let buffer: number[][] = [];
    for (let index = 0; index < WORD_WINDOW_FRAMES + 4; index += 1) buffer = pushWordFrame(buffer, frameOf(index / 100));
    expect(buffer).toHaveLength(WORD_WINDOW_FRAMES);
    expect(buffer[0]).toEqual(frameOf((WORD_WINDOW_FRAMES + 4 - WORD_WINDOW_FRAMES) / 100));
  });
});

describe("test-time augmentation mirror", () => {
  it("negates every landmark x and keeps the presence flags", () => {
    const frame = frameOf(0.2);
    const mirrored = mirrorWordFrame(frame);
    expect(mirrored[0]).toBe(1);
    expect(mirrored[4]).toBeCloseTo(-frame[4]!, 6);
    expect(mirrored[2]).toBe(frame[2]);
    expect(mirrored[3]).toBe(frame[3]);
  });

  it("swaps the two slots only when both hands are present", () => {
    const two = frameOf(0.2, 0.8);
    const mirroredTwo = mirrorWordFrame(two);
    expect(mirroredTwo[0]).toBe(1);
    expect(mirroredTwo[WORD_HAND_VALUES]).toBe(1);
    // Slot 0 after the swap is the mirrored right hand (raw wrist 0.8).
    expect(mirroredTwo[4]).toBeCloseTo(-two[WORD_HAND_VALUES + 4]!, 6);

    const one = frameOf(0.2);
    const mirroredOne = mirrorWordFrame(one);
    expect(mirroredOne[0]).toBe(1);
    expect(mirroredOne[WORD_HAND_VALUES]).toBe(0);
  });

  it("is an exact involution, so a mirrored window mirrors back to the same input", () => {
    const frames = Array.from({ length: WORD_WINDOW_FRAMES }, (_, index) => frameOf(0.2 + index / 100, 0.8 - index / 100));
    const there = mirrorWordWindow(frames);
    const back = mirrorWordWindow(there);
    expect(back).toEqual(frames);
    // Both hands are present in these frames, so the mirror also swaps the slots.
    expect(there[0]![4]).toBeCloseTo(-frames[0]![WORD_HAND_VALUES + 4]!, 6);
  });

  it("averages the two score vectors and rejects mismatched shapes", () => {
    const averaged = averageProbabilities([0.2, 0.8], [0.6, 0.4]);
    expect(averaged?.[0]).toBeCloseTo(0.4, 6);
    expect(averaged?.[1]).toBeCloseTo(0.6, 6);
    expect(averageProbabilities([0.2], [0.6, 0.4])).toBeNull();
  });
});

describe("27 outputs to 23 display meanings", () => {
  const rows = [
    { index: 0, id: "How are you", group: "howareyou", display_ar: "إزيك", display_en: "How are you" },
    { index: 1, id: "howareyou", group: "howareyou", display_ar: "إزيك", display_en: "How are you" },
    { index: 2, id: "father", group: "father", display_ar: "أب", display_en: "Father" },
  ];
  const classNames = ["How are you", "howareyou", "father"];

  it("groups rows by their shared meaning and keeps the first index order", () => {
    const groups = buildWordGroups(rows, classNames);
    expect(groups).not.toBeNull();
    expect(groups).toHaveLength(2);
    expect(groups?.[0]).toMatchObject({ key: "howareyou", ar: "إزيك", indices: [0, 1] });
    expect(groups?.[1]).toMatchObject({ key: "father", indices: [2] });
  });

  it("rejects a grouping file that does not line up with the model's class order", () => {
    expect(buildWordGroups(rows.slice(0, 2), classNames)).toBeNull();
    expect(buildWordGroups([...rows, { ...rows[2]!, index: 2, id: "mother" }], classNames)).toBeNull();
    expect(buildWordGroups([rows[0]!, rows[1]!, { ...rows[2]!, index: 1 }], classNames)).toBeNull();
    expect(buildWordGroups([], classNames)).toBeNull();
  });

  it("sums the softmax mass of every output that shares a meaning", () => {
    const groups = buildWordGroups(rows, classNames);
    expect(groups).not.toBeNull();
    const grouped = groupProbabilities([0.1, 0.25, 0.65], groups!);
    expect(grouped?.[0]).toBeCloseTo(0.35, 6);
    expect(grouped?.[1]).toBeCloseTo(0.65, 6);
    expect(groupProbabilities([0.1, 0.2], groups!)).toBeNull();
  });
});
