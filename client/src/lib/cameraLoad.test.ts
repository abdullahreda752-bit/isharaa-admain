import { describe, expect, it } from "vitest";
import { ANALYSIS_MIN_INTERVAL_MS, analysisIntervalMs, CAPTURE_STEPS, nextCaptureStep } from "./cameraLoad";

describe("camera analysis budget", () => {
  it("never analyses faster than ~14 frames per second", () => {
    expect(ANALYSIS_MIN_INTERVAL_MS).toBe(72);
    expect(analysisIntervalMs(0)).toBe(ANALYSIS_MIN_INTERVAL_MS);
    expect(analysisIntervalMs(8)).toBe(ANALYSIS_MIN_INTERVAL_MS);
    expect(analysisIntervalMs(-5)).toBe(ANALYSIS_MIN_INTERVAL_MS);
  });

  it("pushes the next analysis out when one frame costs more than the budget", () => {
    expect(analysisIntervalMs(40)).toBe(88);
    expect(analysisIntervalMs(100)).toBe(220);
    expect(analysisIntervalMs(5000)).toBe(1500);
  });
});

describe("adaptive capture resolution", () => {
  it("keeps the resolution while frames fit the budget", () => {
    expect(nextCaptureStep(0, 10)).toBe(0);
    expect(nextCaptureStep(1, 45)).toBe(1);
  });

  it("steps one resolution down when frames are too slow", () => {
    expect(nextCaptureStep(0, 46)).toBe(1);
    expect(nextCaptureStep(1, 120)).toBe(2);
  });

  it("never steps past the lowest capture resolution", () => {
    expect(nextCaptureStep(CAPTURE_STEPS.length - 1, 400)).toBe(CAPTURE_STEPS.length - 1);
    expect(nextCaptureStep(9, 400)).toBe(CAPTURE_STEPS.length - 1);
  });
});
