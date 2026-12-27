import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import * as tf from "@tensorflow/tfjs";
import { beforeAll, describe, expect, it } from "vitest";
import classes from "../../public/models/ishara-arabic31/classes.json";
import labelsJson from "@/data/ishara-arabic31.json";
import { normalizeHand, orderLabelsByClasses, readTopScores, type LandmarkPoint } from "./signModel";

/**
 * Synthetic-landmark check of the shipped alphabet classifier.
 *
 * There are no real hand images in this repository, so the hands below are
 * generated: a wrist plus five four-joint fingers, with a seeded jitter per pose.
 * That is enough to prove the artifact is wired correctly (63 features in, 31
 * scores out, index -> letter through classes.json, stable under a translation
 * and a scale change) and that indices 26-28 land on و/ي/ة. It does not measure
 * recognition accuracy on real hands.
 */
const modelDirectory = fileURLToPath(new URL("../../public/models/ishara-arabic31/", import.meta.url));
const FINGER_CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];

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

function syntheticHand(seed: number): LandmarkPoint[] {
  const random = mulberry32(seed);
  const points: LandmarkPoint[] = [{ x: 0.5, y: 0.8, z: 0 }];
  FINGER_CHAINS.forEach((chain, finger) => {
    chain.forEach((_, joint) => {
      points.push({
        x: 0.5 + (finger - 2) * 0.06 + (random() - 0.5) * 0.05,
        y: 0.75 - joint * 0.05 + (random() - 0.5) * 0.05,
        z: (random() - 0.5) * 0.04,
      });
    });
  });
  return points;
}

let model: tf.LayersModel;

async function loadShippedModel(): Promise<tf.LayersModel> {
  const artifacts = JSON.parse(await readFile(join(modelDirectory, "model.json"), "utf8"));
  const weightSpecs = artifacts.weightsManifest.flatMap((group: { weights: unknown[] }) => group.weights);
  const weightBuffers = [];
  for (const group of artifacts.weightsManifest) {
    for (const relativePath of group.paths as string[]) {
      weightBuffers.push(await readFile(join(modelDirectory, relativePath)));
    }
  }
  const weightBuffer = Buffer.concat(weightBuffers);
  const weightData = weightBuffer.buffer.slice(
    weightBuffer.byteOffset,
    weightBuffer.byteOffset + weightBuffer.byteLength,
  );
  return tf.loadLayersModel({
    load: async () => ({ modelTopology: artifacts.modelTopology, weightSpecs, weightData }),
  });
}

function predict(features: number[]): number[] {
  const input = tf.tensor2d([features], [1, 63], "float32");
  try {
    const output = model.predict(input) as tf.Tensor;
    try {
      return Array.from(output.dataSync());
    } finally {
      output.dispose();
    }
  } finally {
    input.dispose();
  }
}

beforeAll(async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  model = await loadShippedModel();
}, 30_000);

describe("shipped alphabet model on synthetic landmarks", () => {
  it("takes 21 landmarks as 63 features and returns 31 class scores", () => {
    const features = normalizeHand(syntheticHand(7));
    expect(features).not.toBeNull();
    expect(features).toHaveLength(63);

    const scores = predict(features!);
    expect(scores).toHaveLength(classes.length);
    expect(scores.every(Number.isFinite)).toBe(true);
    const total = scores.reduce((sum, score) => sum + score, 0);
    expect(total).toBeCloseTo(1, 3);
  });

  it("maps the winning index to the letter in classes.json, not to a local order", () => {
    const ordered = orderLabelsByClasses(classes, labelsJson);
    expect(ordered).not.toBeNull();

    for (let seed = 1; seed <= 12; seed += 1) {
      const scores = predict(normalizeHand(syntheticHand(seed))!);
      const top = readTopScores(scores);
      expect(top).not.toBeNull();
      const index = top!.index;
      expect(index).toBeGreaterThanOrEqual(0);
      expect(index).toBeLessThan(classes.length);
      expect(ordered![index]?.ar).toBe(classes[index]);
    }
  });

  it("keeps indices 26-28 on و/ي/ة so the grid cannot relabel them", () => {
    expect(classes.slice(26, 29)).toEqual(["و", "ي", "ة"]);
    const ordered = orderLabelsByClasses(classes, labelsJson)!;
    expect(ordered[26]?.name).toBe("واو");
    expect(ordered[27]?.name).toBe("ياء");
    expect(ordered[28]?.name).toBe("تاء مربوطة");
  });

  it("gives the same letter for the same hand regardless of where it sits in frame", () => {
    const hand = syntheticHand(3);
    const moved: LandmarkPoint[] = hand.map((point) => ({ x: point.x * 2.5 - 0.4, y: point.y * 2.5 + 0.1, z: point.z * 2.5 }));
    const base = normalizeHand(hand)!;
    const shifted = normalizeHand(moved)!;
    base.forEach((value, index) => expect(shifted[index]).toBeCloseTo(value, 5));

    const first = predict(base);
    const second = predict(shifted);
    first.forEach((score, index) => expect(second[index]).toBeCloseTo(score, 6));
    expect(readTopScores(first)?.index).toBe(readTopScores(second)?.index);
  });

  it("is deterministic across repeated runs", () => {
    const features = normalizeHand(syntheticHand(11))!;
    expect(predict(features)).toEqual(predict(features));
  });

  it("rejects a class list that does not match the label metadata", () => {
    expect(orderLabelsByClasses(["ا"], labelsJson)).toBeNull();
    expect(orderLabelsByClasses([...classes.slice(0, 30), "؟"], labelsJson)).toBeNull();
  });
});
