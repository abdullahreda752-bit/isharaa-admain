#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import * as tf from "@tensorflow/tfjs";

const featureFile = process.argv[2] ?? "/tmp/ishara-arslv12-features.jsonl";
const outputDir = process.argv[3] ?? "/tmp/ishara-arslv12-model";
const windowFrames = 8;
const stride = 2;
const presenceOffsets = [0, 66];

const lines = fs.readFileSync(featureFile, "utf8").trim().split(/\r?\n/);
const header = JSON.parse(lines.shift() ?? "{}");
const meta = header.meta;
if (!meta || !Array.isArray(meta.labels) || meta.labels.length !== 12 || meta.featureSize !== 132 || meta.windowFrames !== windowFrames) {
  throw new Error("Feature metadata does not match the 12-class, two-hand temporal model contract");
}
const videos = lines.filter(Boolean).map((line) => JSON.parse(line));
if (!videos.length || videos.some((video) => !Array.isArray(video.frames) || video.frames.some((frame) => frame.length !== meta.featureSize))) {
  throw new Error("Feature file contains no valid videos or an invalid landmark vector");
}
const labelToId = new Map(meta.labels.map((label, index) => [label, index]));
for (const video of videos) {
  if (labelToId.get(video.label) !== video.labelId || !["train", "validation", "test"].includes(video.split)) {
    throw new Error(`Inconsistent class index or split in video ${video.video}`);
  }
}

function makeWindows(video) {
  const frames = video.frames;
  const samples = [];
  for (let end = 0; end < frames.length; end += stride) {
    const start = Math.max(0, end - windowFrames + 1);
    const sequence = frames.slice(start, end + 1);
    while (sequence.length < windowFrames) sequence.unshift(frames[0]);
    const detected = sequence.filter((frame) => presenceOffsets.some((offset) => frame[offset] > 0)).length;
    if (detected < 4) continue;
    samples.push({ x: sequence.flat(), y: video.labelId, video: video.video, label: video.label, split: video.split });
  }
  return samples;
}

const samples = videos.flatMap(makeWindows);
const train = samples.filter((sample) => sample.split === "train");
const validation = samples.filter((sample) => sample.split === "validation");
const test = samples.filter((sample) => sample.split === "test");
const classCount = meta.labels.length;
const inputSize = windowFrames * meta.featureSize;
const videosBySplit = Object.fromEntries(["train", "validation", "test"].map((split) => [split, new Set(videos.filter((video) => video.split === split).map((video) => video.video)).size]));
const classesBySplit = Object.fromEntries(["train", "validation", "test"].map((split) => [split, new Set(videos.filter((video) => video.split === split).map((video) => video.label)).size]));
if (!train.length || !validation.length || !test.length || classesBySplit.train !== classCount || classesBySplit.validation !== classCount || classesBySplit.test !== classCount) {
  throw new Error("Train, validation, and test must each contain all 12 classes after landmark extraction");
}

await tf.setBackend("cpu");
await tf.ready();
const makeX = (records) => tf.tensor2d(records.map((sample) => sample.x), [records.length, inputSize]);
const makeY = (records) => tf.oneHot(tf.tensor1d(records.map((sample) => sample.y), "int32"), classCount);
const trainX = makeX(train), trainY = makeY(train), valX = makeX(validation), valY = makeY(validation);

const model = tf.sequential();
model.add(tf.layers.dense({ inputShape: [inputSize], units: 96, activation: "relu", kernelRegularizer: tf.regularizers.l2({ l2: 0.001 }) }));
model.add(tf.layers.dropout({ rate: 0.4 }));
model.add(tf.layers.dense({ units: 48, activation: "relu", kernelRegularizer: tf.regularizers.l2({ l2: 0.001 }) }));
model.add(tf.layers.dropout({ rate: 0.25 }));
model.add(tf.layers.dense({ units: classCount, activation: "softmax" }));
model.compile({ optimizer: tf.train.adam(0.0007), loss: "categoricalCrossentropy", metrics: ["accuracy"] });

const best = { loss: Infinity, epoch: 0, wait: 0, weights: [] };
const earlyStop = {
  async onEpochEnd(epoch, logs) {
    const loss = Number(logs?.val_loss ?? Infinity);
    if (loss < best.loss - 1e-4) {
      best.weights.forEach((weight) => weight.dispose());
      best.loss = loss;
      best.epoch = epoch + 1;
      best.wait = 0;
      best.weights = model.getWeights().map((weight) => weight.clone());
    } else if (++best.wait >= 12) {
      model.stopTraining = true;
    }
    if ((epoch + 1) % 10 === 0) console.log(`epoch ${epoch + 1}: loss=${Number(logs?.loss).toFixed(4)} val_loss=${loss.toFixed(4)} val_acc=${Number(logs?.val_acc ?? logs?.val_accuracy ?? 0).toFixed(3)}`);
  },
};
console.log(`Training: videos ${JSON.stringify(videosBySplit)}, windows train=${train.length}, validation=${validation.length}, test=${test.length}, input=${inputSize}`);
const history = await model.fit(trainX, trainY, {
  epochs: 100,
  batchSize: 32,
  shuffle: true,
  validationData: [valX, valY],
  callbacks: [earlyStop],
  verbose: 0,
});
if (best.weights.length) model.setWeights(best.weights);
best.weights.forEach((weight) => weight.dispose());
trainX.dispose(); trainY.dispose(); valX.dispose(); valY.dispose();

const testX = makeX(test);
const prediction = model.predict(testX);
const probabilities = prediction.arraySync();
prediction.dispose();
testX.dispose();
const argmax = (scores) => scores.reduce((bestIndex, score, index) => score > scores[bestIndex] ? index : bestIndex, 0);
const videoVotes = new Map();
let frameHits = 0;
for (let index = 0; index < test.length; index += 1) {
  const sample = test[index];
  const scores = probabilities[index];
  if (argmax(scores) === sample.y) frameHits += 1;
  const row = videoVotes.get(sample.video) ?? { label: sample.label, labelId: sample.y, score: Array(classCount).fill(0), windows: 0 };
  for (let i = 0; i < classCount; i += 1) row.score[i] += scores[i];
  row.windows += 1;
  videoVotes.set(sample.video, row);
}
const videoResults = [...videoVotes.entries()].map(([hash, row]) => {
  const average = row.score.map((score) => score / row.windows);
  const predictedId = argmax(average);
  return { video: hash, label: row.label, predicted: meta.labels[predictedId], correct: predictedId === row.labelId, windows: row.windows, topScore: Number(average[predictedId].toFixed(4)) };
});
const perClass = meta.labels.map((label) => {
  const clips = videoResults.filter((result) => result.label === label);
  const hits = clips.filter((result) => result.correct).length;
  return { label, testVideos: clips.length, correctVideos: hits, videoAccuracy: clips.length ? Number((hits / clips.length).toFixed(4)) : null };
});
const correctVideos = videoResults.filter((result) => result.correct).length;
const report = {
  model: "ARSLVideoDataset phrase prototype",
  input: { frames: windowFrames, featuresPerFrame: meta.featureSize, flattenedSize: inputSize, samplingIntervalMs: meta.sampleIntervalMs, layout: meta.featureLayout },
  classes: meta.labels,
  dataset: { source: meta.source, license: meta.license, uniqueUsableVideos: meta.usableUniqueVideos, conflictingHashesExcluded: meta.excludedConflictingHashes },
  split: { unit: "unique SHA-256 video content, stratified within each label", seed: meta.seed, videosBySplit, classesBySplit, signerIndependent: false, caveat: "Dataset has no signer IDs; this is video-disjoint only, and performance on unseen signers/cameras is unknown." },
  samples: { windowFrames, stride, windowsBySplit: { train: train.length, validation: validation.length, test: test.length } },
  training: { bestEpoch: best.epoch, bestValidationLoss: Number(best.loss.toFixed(4)), epochsCompleted: history.epoch.length, finalValidationAccuracy: Number((history.history.val_acc?.at(-1) ?? history.history.val_accuracy?.at(-1) ?? 0).toFixed(4)) },
  evaluation: { testWindowAccuracy: Number((frameHits / test.length).toFixed(4)), heldOutVideoAccuracy: videoResults.length ? Number((correctVideos / videoResults.length).toFixed(4)) : null, correctVideos, totalHeldOutVideos: videoResults.length, perClass, predictions: videoResults },
  warning: "Experimental closed-set classifier for these 12 dataset labels only. It always selects one supported class; scores are not calibrated probabilities and it is not a general sign-language or Egyptian Arabic conversation translator.",
};

fs.mkdirSync(outputDir, { recursive: true });
await model.save(tf.io.withSaveHandler(async (artifacts) => {
  const parts = Array.isArray(artifacts.weightData) ? artifacts.weightData : [artifacts.weightData];
  const binary = Buffer.concat(parts.map((part) => Buffer.from(part)));
  fs.writeFileSync(path.join(outputDir, "weights.bin"), binary);
  fs.writeFileSync(path.join(outputDir, "model.json"), JSON.stringify({
    format: "layers-model",
    generatedBy: `TensorFlow.js ${tf.version.tfjs}`,
    convertedBy: null,
    modelTopology: artifacts.modelTopology,
    weightsManifest: [{ paths: ["weights.bin"], weights: artifacts.weightSpecs }],
  }));
  return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON", weightSpecsBytes: Buffer.byteLength(JSON.stringify(artifacts.weightSpecs)), weightDataBytes: binary.byteLength } };
}));
fs.writeFileSync(path.join(outputDir, "training-report.json"), JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));
console.log(`Saved model under ${outputDir}`);
model.dispose();
