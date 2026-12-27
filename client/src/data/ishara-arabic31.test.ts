import { describe, expect, it } from "vitest";
import labels from "./ishara-arabic31.json";
import classes from "../../public/models/ishara-arabic31/classes.json";
import model from "../../public/models/ishara-arabic31/model.json";
import { orderLabelsByClasses } from "../lib/signModel";

const expectedOrder = [
  "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر",
  "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف",
  "ق", "ك", "ل", "م", "ن", "ه", "و", "ي", "ة", "لا", "ال",
];

type Layer = { class_name: string; config: { name: string; batch_input_shape?: number[]; units?: number } };
const topology = (model as unknown as {
  modelTopology: { model_config: { class_name: string; config: { layers: Layer[] } } };
}).modelTopology.model_config;

describe("combined Arabic alphabet model", () => {
  it("keeps all 31 unique labels in the reviewed order", () => {
    expect(labels).toHaveLength(31);
    expect(labels.map((label) => label.id)).toEqual(expectedOrder.map((_, index) => String(index)));
    expect(labels.map((label) => label.ar)).toEqual(expectedOrder);
    expect(new Set(labels.map((label) => label.ar)).size).toBe(31);
  });

  it("ships the model's own class order in classes.json", () => {
    expect(classes).toEqual(expectedOrder);
    expect(new Set(classes).size).toBe(31);
  });

  it("resolves every model index to the letter the weights were trained for", () => {
    const ordered = orderLabelsByClasses(classes, labels);
    expect(ordered).not.toBeNull();
    expect(ordered?.map((label) => label.ar)).toEqual(expectedOrder);
    // The hand-written alphabet order this component used to carry had these three
    // swapped, so the old grid labelled و/ي/ة with each other's signs.
    expect(classes.slice(26, 29)).toEqual(["و", "ي", "ة"]);
  });

  it("contains the distinct added class and the merged source label", () => {
    expect(labels[29]?.ar).toBe("لا");
    expect(labels[30]?.ar).toBe("ال");
    expect(labels[30]?.name).toContain("ألف لام");
  });

  it("keeps the TensorFlow.js input and output aligned with the labels", () => {
    const layers = topology.config.layers;
    const inputLayer = layers.find((layer) => layer.class_name === "InputLayer");
    const outputLayer = layers[layers.length - 1];
    expect(topology.class_name).toBe("Sequential");
    expect(inputLayer?.config.batch_input_shape).toEqual([null, 63]);
    expect(outputLayer?.config.units).toBe(labels.length);
    expect(model.weightsManifest.flatMap((group) => group.paths)).toContain("weights.bin");
  });
});
