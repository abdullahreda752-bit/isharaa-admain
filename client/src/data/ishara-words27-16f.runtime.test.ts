import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import * as tf from "@tensorflow/tfjs";
import { describe, expect, it } from "vitest";
import classes from "../../public/models/ishara-words27-16f/classes.json";
import classesUi from "../data/ishara-words27-ui.json";
import { buildWordGroups, groupProbabilities, WORD_FRAME_VALUES, WORD_INPUT_SIZE, WORD_WINDOW_FRAMES, type WordClassRow } from "../lib/wordSequenceModel";

/**
 * The 27-class word model that the /speech page runs. This keeps the artifact
 * loadable in the real tfjs runtime, its input shape aligned with the browser
 * feature encoder, and its class order aligned with the UI label table.
 */
const modelDirectory = fileURLToPath(new URL("../../public/models/ishara-words27-16f/", import.meta.url));

describe("word TensorFlow.js runtime artifact (16 frames x 128 features)", () => {
  it("loads the weights and predicts one score per class", async () => {
    await tf.setBackend("cpu");
    await tf.ready();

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

    const model = await tf.loadLayersModel({
      load: async () => ({ modelTopology: artifacts.modelTopology, weightSpecs, weightData }),
    });
    const input = tf.zeros([1, WORD_WINDOW_FRAMES, WORD_FRAME_VALUES]);
    const prediction = model.predict(input) as tf.Tensor;

    expect(model.inputs[0]?.shape).toEqual([null, WORD_WINDOW_FRAMES, WORD_FRAME_VALUES]);
    expect(model.outputs[0]?.shape).toEqual([null, classes.length]);
    expect(WORD_INPUT_SIZE).toBe(WORD_WINDOW_FRAMES * WORD_FRAME_VALUES);
    expect(classes).toHaveLength(27);
    expect(new Set(classes).size).toBe(27);
    expect(prediction.shape).toEqual([1, 27]);
    expect(Array.from(await prediction.data()).every(Number.isFinite)).toBe(true);

    prediction.dispose();
    input.dispose();
    model.dispose();
  }, 20_000);

  it("maps the 27 model outputs onto 23 display meanings", () => {
    const groups = buildWordGroups(classesUi.classes as WordClassRow[], classes);
    expect(groups).not.toBeNull();
    expect(groups).toHaveLength(23);
    // Every output is covered exactly once, so no class can be dropped or shown twice.
    expect(groups?.flatMap((group) => group.indices).sort((a, b) => a - b)).toEqual(classes.map((_, index) => index));
    expect(groups?.every((group) => group.ar.length > 0 && group.key.length > 0)).toBe(true);
    // The four duplicate pairs share a meaning; "I am sorry" stays on its own.
    const merged = groups?.filter((group) => group.indices.length > 1).map((group) => group.key).sort();
    expect(merged).toEqual(["fine", "howareyou", "sorry", "thanks"]);
    const grouped = groupProbabilities(new Array(classes.length).fill(1 / classes.length), groups!);
    expect(grouped).toHaveLength(23);
    expect(grouped?.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 5);
  });
});
