export const HAND_ABSENCE_RESET_MS = 400;
export const WORD_IDLE_COMMIT_MS = 3000;
/** Closing the word when the hand is lowered (out of frame) — the natural "silence" cue. */
export const WORD_HAND_ABSENCE_COMMIT_MS = 1200;
/** How long a letter must stay gone before the same letter may be accepted again. */
export const LETTER_RELEASE_MS = 400;

export interface AlphabetComposerState {
  currentWord: string;
  words: string[];
  lastAcceptedAt: number | null;
  lastAcceptedLetter: string | null;
  handPresent: boolean;
  handAbsentSince: number | null;
  /** Accepted letter that may not repeat until it is released. */
  pendingRelease: string | null;
  /** When the observed label stopped matching `pendingRelease`. */
  releaseCandidateSince: number | null;
}

export interface AlphabetComposerUpdate {
  state: AlphabetComposerState;
  accepted: boolean;
  committed: string | null;
}

export function createAlphabetComposerState(): AlphabetComposerState {
  return {
    currentWord: "",
    words: [],
    lastAcceptedAt: null,
    lastAcceptedLetter: null,
    handPresent: false,
    handAbsentSince: null,
    pendingRelease: null,
    releaseCandidateSince: null,
  };
}

/** Record that a hand has disappeared; an absence qualifies after 400ms. */
export function markHandAbsent(state: AlphabetComposerState, at: number): AlphabetComposerState {
  if (!state.handPresent && state.handAbsentSince !== null) return state;
  return { ...state, handPresent: false, handAbsentSince: at };
}

/** Record hand appearance without accepting a label (labels should be stable first). */
export function markHandPresent(state: AlphabetComposerState): AlphabetComposerState {
  if (state.handPresent) return state;
  return { ...state, handPresent: true, handAbsentSince: null };
}

/** Release the repeat lock immediately (used when the hand leaves the frame). */
export function releasePendingLetter(state: AlphabetComposerState): AlphabetComposerState {
  if (state.pendingRelease === null && state.releaseCandidateSince === null) return state;
  return { ...state, pendingRelease: null, releaseCandidateSince: null };
}

/**
 * Feed the label the pipeline currently sees (null when nothing is trustworthy).
 * A letter accepted once cannot be accepted again until the observed label has
 * been something else for LETTER_RELEASE_MS, so a held sign never repeats.
 */
export function observeStableLetter(
  state: AlphabetComposerState,
  label: string | null,
  at: number,
): AlphabetComposerState {
  if (state.pendingRelease === null) return state;
  if (label !== null && label === state.pendingRelease) {
    return state.releaseCandidateSince === null ? state : { ...state, releaseCandidateSince: null };
  }
  if (state.releaseCandidateSince === null) return { ...state, releaseCandidateSince: at };
  if (at - state.releaseCandidateSince < LETTER_RELEASE_MS) return state;
  return { ...state, pendingRelease: null, releaseCandidateSince: null };
}

/**
 * Commit the current word when either:
 *  - the hand has been out of frame for WORD_HAND_ABSENCE_COMMIT_MS (the natural pause), or
 *  - no new letter has been accepted for WORD_IDLE_COMMIT_MS (slow-spelling fallback).
 */
export function commitIdleWord(state: AlphabetComposerState, at: number): AlphabetComposerState {
  if (state.currentWord.length === 0 || state.lastAcceptedAt === null) return state;
  const handAway = !state.handPresent && state.handAbsentSince !== null &&
    at - state.handAbsentSince >= WORD_HAND_ABSENCE_COMMIT_MS;
  const quiet = at - state.lastAcceptedAt >= WORD_IDLE_COMMIT_MS;
  if (!handAway && !quiet) return state;

  return {
    ...state,
    currentWord: "",
    words: [...state.words, state.currentWord],
    lastAcceptedAt: null,
  };
}

/** Explicit word break (the space control): commit the current word right away. */
export function commitWord(state: AlphabetComposerState): AlphabetComposerState {
  if (state.currentWord.length === 0) return state;
  return {
    ...state,
    currentWord: "",
    words: [...state.words, state.currentWord],
    lastAcceptedAt: null,
  };
}

/** Remove the last accepted letter of the current word (keyboard correction). */
export function deleteLastLetter(state: AlphabetComposerState): AlphabetComposerState {
  if (state.currentWord.length === 0) return state;
  const currentWord = state.currentWord.slice(0, -1);
  return { ...state, currentWord, lastAcceptedLetter: currentWord.at(-1) ?? null };
}

/** Accept a stable non-empty label, committing an expired word before starting another. */
export function acceptStableLetter(
  state: AlphabetComposerState,
  letter: string,
  at: number,
): AlphabetComposerUpdate {
  const expired = commitIdleWord(state, at);
  const committed = expired !== state ? state.currentWord : null;
  if (!letter) return { state: expired, accepted: false, committed };
  if (expired.pendingRelease === letter) return { state: expired, accepted: false, committed };

  return {
    state: {
      ...expired,
      currentWord: expired.currentWord + letter,
      lastAcceptedAt: at,
      lastAcceptedLetter: letter,
      pendingRelease: letter,
      releaseCandidateSince: null,
      handPresent: true,
      handAbsentSince: null,
    },
    accepted: true,
    committed,
  };
}
