import { describe, expect, it } from "vitest";
import { addToQueue, approvedEntries, isReviewItem, removeRejected, setItemStatus, type ReviewItem } from "./review";

const item = (id: string, status: ReviewItem["status"], videoUrl = "https://drive.google.com/file/d/abc/view"): ReviewItem => ({
  id,
  word: "ماء زمزم",
  dialect: "egyptian",
  description: "",
  donor: "",
  fileName: "ماء-زمزم.webm",
  videoUrl,
  code: "CODE",
  status,
  addedAt: "2026-12-27T00:00:00.000Z",
});

describe("review queue", () => {
  it("keeps the newest submission first and never duplicates an id", () => {
    const first = addToQueue([], item("a", "pending"));
    const second = addToQueue(first, item("b", "pending"));
    expect(second.map((entry) => entry.id)).toEqual(["b", "a"]);
    const again = addToQueue(second, item("a", "pending"));
    expect(again.map((entry) => entry.id)).toEqual(["a", "b"]);
  });

  it("records the decision time and clears it when an item goes back to review", () => {
    const queue = [item("a", "pending")];
    const approved = setItemStatus(queue, "a", "approved", new Date("2026-12-27T10:00:00.000Z"));
    expect(approved[0].status).toBe("approved");
    expect(approved[0].decidedAt).toBe("2026-12-27T10:00:00.000Z");
    const back = setItemStatus(approved, "a", "pending");
    expect(back[0].decidedAt).toBeUndefined();
  });

  it("drops rejected items on cleanup", () => {
    const queue = [item("a", "approved"), item("b", "rejected")];
    expect(removeRejected(queue).map((entry) => entry.id)).toEqual(["a"]);
  });

  it("turns approved items with a link into catalog entries", () => {
    const queue = [item("a", "approved"), item("b", "rejected"), item("c", "approved", "")];
    const entries = approvedEntries(queue);
    expect(entries).toHaveLength(1);
    expect(entries[0].title).toBe("ماء زمزم");
    expect(entries[0].videoUrl).toBe("https://drive.google.com/file/d/abc/view");
  });

  it("ignores anything in storage that is not a review item", () => {
    expect(isReviewItem(item("a", "pending"))).toBe(true);
    expect(isReviewItem({ id: "x" })).toBe(false);
    expect(isReviewItem(null)).toBe(false);
  });
});
