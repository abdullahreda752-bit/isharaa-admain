import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import * as tf from "@tensorflow/tfjs";
import { describe, expect, it } from "vitest";

const modelDirectory = fileURLToPath(new URL("../../public/models/arslv-phrases12/", import.meta.url));

describe("12-phrase TensorFlow.js runtime artifact", () => {
  it("loads the trained weights and predicts 12 finite scores from 1056 features", async () => {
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
      load: async () => ({
        modelTopology: artifacts.modelTopology,
        weightSpecs,
        weightData,
      }),
    });
    const input = tf.zeros([1, 1056]);
    const prediction = model.predict(input) as tf.Tensor;

    expect(model.inputs[0]?.shape).toEqual([null, 1056]);
    expect(model.outputs[0]?.shape).toEqual([null, 12]);
    expect(prediction.shape).toEqual([1, 12]);
    expect(Array.from(await prediction.data()).every(Number.isFinite)).toBe(true);

    prediction.dispose();
    input.dispose();
    model.dispose();
  }, 20_000);
});
