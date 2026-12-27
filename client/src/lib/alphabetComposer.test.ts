import { describe, expect, it } from "vitest";
import {
  acceptStableLetter,
  commitIdleWord,
  commitWord,
  createAlphabetComposerState,
  deleteLastLetter,
  HAND_ABSENCE_RESET_MS,
  LETTER_RELEASE_MS,
  markHandAbsent,
  markHandPresent,
  observeStableLetter,
  releasePendingLetter,
  WORD_IDLE_COMMIT_MS,
} from "./alphabetComposer";

describe("alphabet composer", () => {
  it("accepts a new stable letter and starts the word", () => {
    const result = acceptStableLetter(createAlphabetComposerState(), "A", 10);
    expect(result.accepted).toBe(true);
    expect(result.state.currentWord).toBe("A");
    expect(result.state.lastAcceptedAt).toBe(10);
  });

  it("does not repeat the accepted letter while that letter is still observed", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    for (let at = 50; at <= 5000; at += 50) {
      state = observeStableLetter(state, "A", at);
      expect(acceptStableLetter(state, "A", at).accepted).toBe(false);
    }
    expect(state.currentWord).toBe("A");
  });

  it("accepts a different letter as soon as it becomes stable", () => {
    const state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    const result = acceptStableLetter(observeStableLetter(state, "B", 100), "B", 600);
    expect(result.accepted).toBe(true);
    expect(result.state.currentWord).toBe("AB");
  });

  it("accepts the same letter again once it has been released", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    state = observeStableLetter(state, "A", 100);
    state = observeStableLetter(state, "B", 200);
    expect(state.pendingRelease).toBe("A");
    state = observeStableLetter(state, "B", 200 + LETTER_RELEASE_MS - 1);
    expect(state.pendingRelease).toBe("A");
    state = observeStableLetter(state, "B", 200 + LETTER_RELEASE_MS);
    expect(state.pendingRelease).toBeNull();
    const result = acceptStableLetter(state, "A", 700);
    expect(result.accepted).toBe(true);
    expect(result.state.currentWord).toBe("AA");
  });

  it("releases the repeat lock when the hand leaves the frame", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    state = markHandAbsent(state, 100);
    state = observeStableLetter(state, null, 100);
    state = observeStableLetter(state, null, 100 + HAND_ABSENCE_RESET_MS);
    expect(state.pendingRelease).toBeNull();
    state = markHandPresent(state);
    expect(acceptStableLetter(state, "A", 900).accepted).toBe(true);
  });

  it("releases the repeat lock explicitly", () => {
    const state = releasePendingLetter(acceptStableLetter(createAlphabetComposerState(), "A", 0).state);
    expect(state.pendingRelease).toBeNull();
    expect(acceptStableLetter(state, "A", 10).accepted).toBe(true);
  });

  it("refreshes the completion deadline for each newly accepted letter", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    state = acceptStableLetter(observeStableLetter(state, "B", 2500), "B", 2999).state;
    expect(commitIdleWord(state, 5998).currentWord).toBe("AB");
    expect(commitIdleWord(state, 5999)).toMatchObject({ currentWord: "", words: ["AB"] });
  });

  it("commits after WORD_IDLE_COMMIT_MS of inactivity and clears the current word", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 50).state;
    state = commitIdleWord(state, 50 + WORD_IDLE_COMMIT_MS - 1);
    expect(state.words).toEqual([]);
    state = commitIdleWord(state, 50 + WORD_IDLE_COMMIT_MS);
    expect(state).toMatchObject({ currentWord: "", words: ["A"], lastAcceptedAt: null });
  });

  it("keeps the repeat lock after a word is committed, so a held letter is not re-added", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    state = commitIdleWord(state, WORD_IDLE_COMMIT_MS);
    expect(acceptStableLetter(observeStableLetter(state, "A", WORD_IDLE_COMMIT_MS + 100), "A", WORD_IDLE_COMMIT_MS + 100).accepted).toBe(false);
  });

  it("commits the current word immediately on an explicit space", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    state = commitWord(state);
    expect(state).toMatchObject({ currentWord: "", words: ["A"], lastAcceptedAt: null });
    expect(commitWord(state)).toBe(state);
  });

  it("starts a new word after the explicit space", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    state = commitWord(state);
    const next = acceptStableLetter(observeStableLetter(state, "B", 100), "B", 600);
    expect(next.accepted).toBe(true);
    expect(next.state).toMatchObject({ currentWord: "B", words: ["A"] });
  });

  it("commits an expired word before accepting the next letter", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    const result = acceptStableLetter(observeStableLetter(state, "B", 2900), "B", 3000);
    expect(result.committed).toBe("A");
    expect(result.accepted).toBe(true);
    expect(result.state).toMatchObject({ currentWord: "B", words: ["A"], lastAcceptedAt: 3000 });
  });

  it("removes the last accepted letter without dropping the word", () => {
    let state = acceptStableLetter(createAlphabetComposerState(), "A", 0).state;
    state = acceptStableLetter(observeStableLetter(state, "B", 100), "B", 600).state;
    expect(deleteLastLetter(state)).toMatchObject({ currentWord: "A", lastAcceptedLetter: "A" });
    expect(deleteLastLetter(deleteLastLetter(state))).toMatchObject({ currentWord: "", lastAcceptedLetter: null });
    expect(deleteLastLetter(createAlphabetComposerState())).toEqual(createAlphabetComposerState());
  });

  it("never creates an empty word", () => {
    const initial = createAlphabetComposerState();
    expect(commitIdleWord(initial, 10000)).toBe(initial);
    expect(commitWord(initial)).toBe(initial);
    expect(acceptStableLetter(initial, "", 10000)).toMatchObject({ accepted: false, committed: null });
    expect(initial.words).toEqual([]);
  });
});
