import { normalizeHand, type LandmarkPoint } from "./signModel";

/**
 * Feature contract of the two shipped word models (`ishara-words447-12f` and
 * `ishara-words57-eg`), exported together with the weights.
 *
 * One frame = 128 hand values + 30 geometry values = 158.
 * The first 128 are two hand slots x [present, ...63]: wrist-relative,
 * max-radius-normalised landmarks, slots sorted by raw wrist x. The last 30 are
 * 15 numbers per hand: 5 wrist->tip distances, 4 adjacent-tip distances, 5
 * tip->MCP distances, and the z component of the palm normal
 * cross(p5 - wrist, p17 - wrist) / |...|, each multiplied by the hand's present flag.
 * A window is 12 frames of that, flattened to 1896 values.
 */
export const WORD_HAND_VALUES = 64;
export const WORD_HANDS_VALUES = 128;
export const WORD_GEO_VALUES = 30;
export const WORD_FRAME_VALUES = WORD_HANDS_VALUES + WORD_GEO_VALUES;
export const WORD_WINDOW_FRAMES = 12;
export const WORD_INPUT_SIZE = WORD_FRAME_VALUES * WORD_WINDOW_FRAMES;

const TIP = [4, 8, 12, 16, 20];
const MCP = [1, 5, 9, 13, 17];

/** One row of a model's `ui.json`: a model output and the meaning it shows. */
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
  return points.length === 21 && points.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));
}

function emptySlot(): number[] {
  return new Array<number>(WORD_HAND_VALUES).fill(0);
}

function encodeSlots(hands: LandmarkPoint[][]): number[][] {
  const usable = hands.filter(isValidHand).sort((l, r) => (l[0]?.x ?? 0) - (r[0]?.x ?? 0)).slice(0, 2);
  const slots = usable.map((hand) => {
    const normalized = normalizeHand(hand);
    return normalized ? [1, ...normalized] : emptySlot();
  });
  while (slots.length < 2) slots.push(emptySlot());
  return slots;
}

function slotGeometry(slot: number[]): number[] {
  const present = slot[0] ?? 0;
  const pts: number[][] = [];
  for (let i = 0; i < 21; i += 1) pts.push([slot[1 + i * 3] ?? 0, slot[2 + i * 3] ?? 0, slot[3 + i * 3] ?? 0]);
  const d = (a: number, b: number): number =>
    Math.hypot(pts[a]![0]! - pts[b]![0]!, pts[a]![1]! - pts[b]![1]!, pts[a]![2]! - pts[b]![2]!);
  const values: number[] = [];
  for (const tip of TIP) values.push(d(tip, 0));
  for (let i = 0; i < TIP.length - 1; i += 1) values.push(d(TIP[i]!, TIP[i + 1]!));
  for (let i = 0; i < TIP.length; i += 1) values.push(d(TIP[i]!, MCP[i]!));
  const v1 = [pts[5]![0]! - pts[0]![0]!, pts[5]![1]! - pts[0]![1]!, pts[5]![2]! - pts[0]![2]!];
  const v2 = [pts[17]![0]! - pts[0]![0]!, pts[17]![1]! - pts[0]![1]!, pts[17]![2]! - pts[0]![2]!];
  const nz = v1[0]! * v2[1]! - v1[1]! * v2[0]!;
  const len = Math.hypot(v1[1]! * v2[2]! - v1[2]! * v2[1]!, v1[2]! * v2[0]! - v1[0]! * v2[2]!, nz) + 1e-6;
  values.push(nz / len);
  return values.map((value) => value * present);
}

function geometryForSlots(slots: number[][]): number[] {
  return [...slotGeometry(slots[0]!), ...slotGeometry(slots[1]!)];
}

export function encodeWordFrame(hands: LandmarkPoint[][]): number[] {
  const slots = encodeSlots(hands);
  return [...slots.flat(), ...geometryForSlots(slots)];
}

export function hasHandInWordFrame(frame: number[]): boolean {
  return frame.length === WORD_FRAME_VALUES && (frame[0] === 1 || frame[WORD_HAND_VALUES] === 1);
}

export function pushWordFrame(buffer: number[][], frame: number[], size: number = WORD_WINDOW_FRAMES): number[][] {
  const next = [...buffer, frame];
  return next.length > size ? next.slice(next.length - size) : next;
}

export function flattenWordWindow(frames: number[][]): number[] | null {
  if (frames.length < WORD_WINDOW_FRAMES) return null;
  const window = frames.slice(-WORD_WINDOW_FRAMES);
  if (window.some((frame) => frame.length !== WORD_FRAME_VALUES || frame.some((value) => !Number.isFinite(value)))) return null;
  return window.flat();
}

/** Mirror one frame: negate x on the hand values, swap slots when both hands are present, then recompute geometry. */
export function mirrorWordFrame(frame: number[]): number[] {
  if (frame.length !== WORD_FRAME_VALUES) return [...frame];
  const hands = frame.slice(0, WORD_HANDS_VALUES);
  for (let slot = 0; slot < 2; slot += 1) {
    const base = slot * WORD_HAND_VALUES;
    for (let offset = base + 1; offset < base + WORD_HAND_VALUES; offset += 3) {
      const value = -hands[offset]!;
      hands[offset] = value === 0 ? 0 : value;
    }
  }
  if ((frame[0] ?? 0) > 0.5 && (frame[WORD_HAND_VALUES] ?? 0) > 0.5) {
    for (let offset = 0; offset < WORD_HAND_VALUES; offset += 1) {
      const left = hands[offset]!;
      hands[offset] = hands[WORD_HAND_VALUES + offset]!;
      hands[WORD_HAND_VALUES + offset] = left;
    }
  }
  const slots = [hands.slice(0, WORD_HAND_VALUES), hands.slice(WORD_HAND_VALUES)];
  return [...hands, ...geometryForSlots(slots)];
}

export function mirrorWordWindow(frames: number[][]): number[][] {
  return frames.map(mirrorWordFrame);
}

/** Average probability vectors of equal length; used for the mirror pass and for the 3-model ensemble. */
export function averageProbabilities(first: number[], second: number[]): number[] | null {
  if (first.length === 0 || first.length !== second.length) return null;
  const result = new Array<number>(first.length);
  for (let index = 0; index < first.length; index += 1) result[index] = ((first[index] ?? 0) + (second[index] ?? 0)) / 2;
  return result;
}

/** Average any number of equal-length probability vectors (the shipped models are averaged this way). */
export function averageManyProbabilities(vectors: number[][]): number[] | null {
  if (vectors.length === 0) return null;
  const length = vectors[0]!.length;
  if (length === 0 || vectors.some((vector) => vector.length !== length)) return null;
  const result = new Array<number>(length).fill(0);
  for (const vector of vectors) {
    for (let index = 0; index < length; index += 1) result[index]! += (vector[index] ?? 0) / vectors.length;
  }
  return result;
}

/** Display groups straight from the file, for the first paint before the models have loaded. */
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
 * Build the display meanings from the UI file, checking it against the class order the
 * exported models emit. Every output must be covered exactly once and its `id` must
 * match `classes.json[index]`, so a stale UI file fails loudly.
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

/** Sum the probability of every output that belongs to the same display meaning. */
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
