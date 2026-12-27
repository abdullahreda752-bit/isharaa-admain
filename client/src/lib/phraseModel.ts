export type PhrasePoint = { x: number; y: number; z: number };

export const PHRASE_HAND_FEATURES = 66;
export const PHRASE_FRAME_FEATURES = PHRASE_HAND_FEATURES * 2;
export const PHRASE_WINDOW_FRAMES = 8;
export const PHRASE_INPUT_SIZE = PHRASE_FRAME_FEATURES * PHRASE_WINDOW_FRAMES;

function encodeHand(points: PhrasePoint[]): number[] | null {
  if (points.length !== 21 || points.some((point) => !Number.isFinite(point.x) || !Number.isFinite(point.y) || !Number.isFinite(point.z))) return null;
  const wrist = points[0];
  if (!wrist) return null;
  const relative: number[] = [];
  let scale = 0;
  for (const point of points) {
    const x = point.x - wrist.x;
    const y = point.y - wrist.y;
    const z = point.z - wrist.z;
    relative.push(x, y, z);
    scale = Math.max(scale, Math.hypot(x, y, z));
  }
  scale ||= 1;
  return [1, wrist.x, wrist.y, ...relative.map((value) => Number((value / scale).toFixed(5)))];
}

/** Mirrors scripts/extract_arslv12_features.py: sort hands by wrist x, keep two 66-value slots. */
export function encodePhraseFrame(hands: PhrasePoint[][]): number[] {
  const encoded = hands.map(encodeHand).filter((hand): hand is number[] => hand !== null);
  encoded.sort((left, right) => left[1] - right[1]);
  const slots = encoded.slice(0, 2);
  while (slots.length < 2) slots.push(new Array<number>(PHRASE_HAND_FEATURES).fill(0));
  return slots.flat();
}

/** Return a fixed-size flattened sliding window, or null until enough frames are available. */
export function flattenPhraseWindow(frames: number[][]): number[] | null {
  if (frames.length < PHRASE_WINDOW_FRAMES) return null;
  const window = frames.slice(-PHRASE_WINDOW_FRAMES);
  if (window.some((frame) => frame.length !== PHRASE_FRAME_FEATURES || frame.some((value) => !Number.isFinite(value)))) return null;
  return window.flat();
}

export function hasHandInFrame(frame: number[]): boolean {
  return frame.length === PHRASE_FRAME_FEATURES && (frame[0] === 1 || frame[PHRASE_HAND_FEATURES] === 1);
}
