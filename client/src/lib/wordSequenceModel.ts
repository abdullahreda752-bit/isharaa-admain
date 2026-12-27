import { normalizeHand, type LandmarkPoint } from "./signModel";

/**
 * Feature contract of the 27-class word model (`client/public/models/ishara-words27-16f`).
 *
 * One frame = two hand slots x 64 values, each slot `[present, ...63]`, where the 63
 * values are the same wrist-relative, max-radius-normalised vector the letter model
 * uses. Slot 0 is the hand with the smallest RAW wrist x (the raw x is read before
 * normalisation, exactly like `canonical_hands()` in the training script); a missing
 * slot is all zeros. A window is 16 frames of that, flattened to 2048 values.
 */
export const WORD_HAND_VALUES = 64;
export const WORD_FRAME_VALUES = WORD_HAND_VALUES * 2;
export const WORD_WINDOW_FRAMES = 16;
export const WORD_INPUT_SIZE = WORD_FRAME_VALUES * WORD_WINDOW_FRAMES;

/** One row of the model's `classes_ui.json`: a model output and the meaning it shows. */
export interface WordClassRow {
  index: number;
  id: string;
  group: string;
  display_ar: string;
  display_en: string;
}

/** One displayed meaning: every model output that shares a group, summed before the gate. */
export interface WordGroup {
  key: string;
  ar: string;
  en: string;
  indices: number[];
}

function isValidHand(points: LandmarkPoint[]): boolean {
  return points.length === 21 && points.every((point) => Number.isFinite(point.x) && Number.isFinite(point.y) && Number.isFinite(point.z));
}

function emptySlot(): number[] {
  return new Array<number>(WORD_HAND_VALUES).fill(0);
}

/** Encode one frame: sort the detected hands by raw wrist x, keep two slots. */
export function encodeWordFrame(hands: LandmarkPoint[][]): number[] {
  const usable = hands.filter(isValidHand).sort((left, right) => (left[0]?.x ?? 0) - (right[0]?.x ?? 0)).slice(0, 2);
  const slots = usable.map((hand) => {
    const normalized = normalizeHand(hand);
    return normalized ? [1, ...normalized] : emptySlot();
  });
  while (slots.length < 2) slots.push(emptySlot());
  return slots.flat();
}

export function hasHandInWordFrame(frame: number[]): boolean {
  return frame.length === WORD_FRAME_VALUES && (frame[0] === 1 || frame[WORD_HAND_VALUES] === 1);
}

/** Append a frame to the rolling window and keep only the newest `size` frames. */
export function pushWordFrame(buffer: number[][], frame: number[], size: number = WORD_WINDOW_FRAMES): number[][] {
  const next = [...buffer, frame];
  return next.length > size ? next.slice(next.length - size) : next;
}

/** Flatten the newest 16 valid frames, or null until the window is full. */
export function flattenWordWindow(frames: number[][]): number[] | null {
  if (frames.length < WORD_WINDOW_FRAMES) return null;
  const window = frames.slice(-WORD_WINDOW_FRAMES);
  if (window.some((frame) => frame.length !== WORD_FRAME_VALUES || frame.some((value) => !Number.isFinite(value)))) return null;
  return window.flat();
}

/**
 * Left/right mirror of one frame, matching `mirror_batch()` in the training script:
 * negate the x of every landmark, then swap the two slots only when both hands are
 * present (the slot order is canonical, so a single hand keeps its slot).
 */
export function mirrorWordFrame(frame: number[]): number[] {
  if (frame.length !== WORD_FRAME_VALUES) return [...frame];
  const mirrored = frame.slice();
  for (let slot = 0; slot < 2; slot += 1) {
    const base = slot * WORD_HAND_VALUES;
    for (let offset = base + 1; offset < base + WORD_HAND_VALUES; offset += 3) {
      const value = -mirrored[offset]!;
      mirrored[offset] = value === 0 ? 0 : value;
    }
  }
  if (frame[0]! > 0.5 && frame[WORD_HAND_VALUES]! > 0.5) {
    for (let offset = 0; offset < WORD_HAND_VALUES; offset += 1) {
      const left = mirrored[offset]!;
      mirrored[offset] = mirrored[WORD_HAND_VALUES + offset]!;
      mirrored[WORD_HAND_VALUES + offset] = left;
    }
  }
  return mirrored;
}

export function mirrorWordWindow(frames: number[][]): number[][] {
  return frames.map(mirrorWordFrame);
}

/** Average two probability vectors; used for test-time augmentation. */
export function averageProbabilities(first: number[], second: number[]): number[] | null {
  if (first.length === 0 || first.length !== second.length) return null;
  const result = new Array<number>(first.length);
  for (let index = 0; index < first.length; index += 1) result[index] = ((first[index] ?? 0) + (second[index] ?? 0)) / 2;
  return result;
}

/**
 * Display groups straight from the file, for the first paint before the model has
 * loaded. Not validated against `classes.json`; the runtime replaces it with
 * `buildWordGroups()` once the artifact is in hand.
 */
export function displayGroupsFromRows(rows: WordClassRow[]): WordGroup[] {
  const groups: WordGroup[] = [];
  const byKey = new Map<string, WordGroup>();
  for (const row of [...rows].sort((left, right) => left.index - right.index)) {
    const existing = byKey.get(row.group);
    if (existing) {
      existing.indices.push(row.index);
      continue;
    }
    const group: WordGroup = { key: row.group, ar: row.display_ar, en: row.display_en || row.group, indices: [row.index] };
    byKey.set(row.group, group);
    groups.push(group);
  }
  return groups;
}

/**
 * Build the 23 display meanings from `classes_ui.json`, checking it against the class
 * order the exported model actually emits. Every model output must be covered exactly
 * once and its `id` must match `classes.json[index]`, so a stale grouping file fails
 * loudly instead of showing the wrong meaning.
 */
export function buildWordGroups(rows: WordClassRow[], classNames: string[]): WordGroup[] | null {
  if (!Array.isArray(rows) || rows.length === 0 || rows.length !== classNames.length) return null;
  const seen = new Set<number>();
  const ordered = [...rows].sort((left, right) => left.index - right.index);
  const groups: WordGroup[] = [];
  const byKey = new Map<string, WordGroup>();
  for (const row of ordered) {
    if (!Number.isInteger(row.index) || row.index < 0 || row.index >= classNames.length) return null;
    if (seen.has(row.index)) return null;
    seen.add(row.index);
    if (classNames[row.index] !== row.id) return null;
    if (typeof row.group !== "string" || row.group.length === 0) return null;
    if (typeof row.display_ar !== "string" || row.display_ar.length === 0) return null;
    const existing = byKey.get(row.group);
    if (existing) {
      existing.indices.push(row.index);
      continue;
    }
    const group: WordGroup = { key: row.group, ar: row.display_ar, en: row.display_en || row.group, indices: [row.index] };
    byKey.set(row.group, group);
    groups.push(group);
  }
  return seen.size === classNames.length ? groups : null;
}

/**
 * Sum the softmax probability of every output that belongs to the same display meaning.
 * Duplicate pairs from the two recording sources split their mass, so the gate and the
 * argmax both work on the summed vector.
 */
export function groupProbabilities(scores: number[], groups: WordGroup[]): number[] | null {
  if (!Array.isArray(scores) || scores.length === 0 || groups.length === 0) return null;
  const result = new Array<number>(groups.length).fill(0);
  for (let groupIndex = 0; groupIndex < groups.length; groupIndex += 1) {
    const group = groups[groupIndex]!;
    let total = 0;
    for (const index of group.indices) {
      const value = scores[index];
      if (typeof value !== "number" || !Number.isFinite(value)) return null;
      total += value;
    }
    result[groupIndex] = total;
  }
  return result;
}
