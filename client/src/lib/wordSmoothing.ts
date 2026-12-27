// Temporal smoothing for word decisions: decide on the last ~1 second of predictions
// instead of on a single window, so the shown word does not flip on one noisy frame.
//
// Nothing here runs unless USE_TEMPORAL_SMOOTHING in SpeechTranslator.tsx is turned on.

export type WordSample = { index: number; score: number; at: number };

export type SmoothDecision = { index: number; score: number; share: number; count: number };

/** Keep the samples from the last `windowMs` milliseconds. */
export function pushWordSample(buffer: WordSample[], sample: WordSample, windowMs: number): WordSample[] {
  const next = buffer.concat(sample);
  const cutoff = sample.at - windowMs;
  return next.filter((item) => item.at >= cutoff);
}

/**
 * Majority over the buffered samples.
 * Returns null until there are at least `minCount` samples, the winning meaning has at least
 * `minShare` of them, and its mean confidence clears `minScore`.
 */
export function smoothWordDecision(
  buffer: WordSample[],
  options: { minScore: number; minShare: number; minCount: number },
): SmoothDecision | null {
  const { minScore, minShare, minCount } = options;
  if (buffer.length < minCount) return null;
  const counts = new Map<number, number>();
  const sums = new Map<number, number>();
  for (const item of buffer) {
    counts.set(item.index, (counts.get(item.index) ?? 0) + 1);
    sums.set(item.index, (sums.get(item.index) ?? 0) + item.score);
  }
  let bestIndex = -1;
  let bestCount = 0;
  for (const [index, count] of counts) {
    if (count > bestCount || (count === bestCount && (sums.get(index) ?? 0) > (sums.get(bestIndex) ?? 0))) {
      bestIndex = index;
      bestCount = count;
    }
  }
  if (bestIndex < 0) return null;
  const share = bestCount / buffer.length;
  const score = (sums.get(bestIndex) ?? 0) / bestCount;
  if (share < minShare || score < minScore) return null;
  return { index: bestIndex, score, share, count: bestCount };
}
