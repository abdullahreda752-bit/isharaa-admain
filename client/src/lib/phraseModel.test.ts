import { describe, expect, it } from "vitest";
import { encodePhraseFrame, flattenPhraseWindow, hasHandInFrame, PHRASE_FRAME_FEATURES, PHRASE_HAND_FEATURES, PHRASE_INPUT_SIZE, PHRASE_WINDOW_FRAMES } from "./phraseModel";

const hand = (wristX: number): { x: number; y: number; z: number }[] => Array.from({ length: 21 }, (_, index) => ({ x: wristX + index / 100, y: 0.5 + index / 200, z: index / 500 }));

describe("12-phrase camera feature contract", () => {
  it("encodes zero, one, or two hands into the fixed training frame width", () => {
    const empty = encodePhraseFrame([]);
    const one = encodePhraseFrame([hand(0.4)]);
    const two = encodePhraseFrame([hand(0.8), hand(0.2)]);
    expect(empty).toHaveLength(PHRASE_FRAME_FEATURES);
    expect(empty.every((value) => value === 0)).toBe(true);
    expect(one).toHaveLength(132);
    expect(one[0]).toBe(1);
    expect(one[PHRASE_HAND_FEATURES]).toBe(0);
    expect(two[1]).toBe(0.2);
    expect(two[PHRASE_HAND_FEATURES + 1]).toBe(0.8);
    expect(hasHandInFrame(one)).toBe(true);
    expect(hasHandInFrame(empty)).toBe(false);
  });

  it("requires exactly eight valid chronological frames per model input", () => {
    const frame = encodePhraseFrame([hand(0.5)]);
    expect(flattenPhraseWindow(Array.from({ length: PHRASE_WINDOW_FRAMES - 1 }, () => frame))).toBeNull();
    const flattened = flattenPhraseWindow(Array.from({ length: PHRASE_WINDOW_FRAMES }, () => frame));
    expect(flattened).toHaveLength(PHRASE_INPUT_SIZE);
    expect(flattenPhraseWindow([frame, [...frame, 1], ...Array.from({ length: 7 }, () => frame)])).toBeNull();
  });
});
