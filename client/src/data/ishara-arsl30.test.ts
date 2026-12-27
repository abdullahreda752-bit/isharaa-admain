import { describe, expect, it } from "vitest";
import labels from "./ishara-arsl30.json";
import model from "../../public/models/ishara-arsl30/model.json";

const csvOrder = [
  "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر",
  "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف",
  "ق", "ك", "ل", "م", "ن", "ه", "و", "ي", "ة", "لا",
];

describe("Kaggle ArSL class labels", () => {
  it("keeps all 30 classes in the class_mapping.csv output order", () => {
    expect(labels).toHaveLength(30);
    expect(labels.map((label) => label.id)).toEqual(csvOrder.map((_, index) => String(index)));
    expect(labels.map((label) => label.ar)).toEqual(csvOrder);
    expect(new Set(labels.map((label) => label.ar)).size).toBe(30);
  });

  it("includes the two additional source classes", () => {
    expect(labels[28]?.ar).toBe("ة");
    expect(labels[29]?.ar).toBe("لا");
  });

  it("keeps the TensorFlow.js model input and output aligned with the labels", () => {
    const config = model.modelTopology.model_config.config;
    const inputName = config.input_layers[0][0];
    const outputName = config.output_layers[0][0];
    const inputLayer = config.layers.find((layer) => layer.name === inputName);
    const outputLayer = config.layers.find((layer) => layer.name === outputName);
    expect(inputLayer?.config.batch_input_shape).toEqual([null, 63]);
    expect(outputLayer?.config.units).toBe(labels.length);
    expect(model.weightsManifest[0]?.paths).toContain("group1-shard1of1.bin");
  });
});
