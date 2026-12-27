import type { Dialect } from "./dialect";
import { buildDonatedEntry, type DonationDraft } from "./donation";
import type { SignEntry } from "./signDictionary";

export type ReviewStatus = "pending" | "approved" | "rejected";

export interface ReviewItem {
  id: string;
  word: string;
  dialect: Dialect;
  description: string;
  donor: string;
  fileName: string;
  videoUrl: string;
  code: string;
  status: ReviewStatus;
  addedAt: string;
  decidedAt?: string;
}

export const REVIEW_STORAGE_KEY = "ishara.review.queue.v1";
export const REVIEW_UNLOCK_KEY = "ishara.review.unlocked";

/**
 * A passphrase keeps the review page away from casual visitors. It is compiled into the page, so
 * it is a deterrent, not real access control: anything that lives in the browser can be read.
 * Real protection needs a server.
 */
export const REVIEW_PASSPHRASE = "ishara-admin";

function storage(): Storage | null {
  try {
    return typeof localStorage === "undefined" ? null : localStorage;
  } catch {
    return null;
  }
}

export function isReviewItem(value: unknown): value is ReviewItem {
  if (!value || typeof value !== "object") return false;
  const item = value as Record<string, unknown>;
  return (
    typeof item.id === "string" &&
    typeof item.word === "string" &&
    typeof item.videoUrl === "string" &&
    typeof item.status === "string" &&
    ["pending", "approved", "rejected"].includes(item.status)
  );
}

export function loadQueue(): ReviewItem[] {
  const store = storage();
  if (!store) return [];
  try {
    const raw = store.getItem(REVIEW_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter(isReviewItem) : [];
  } catch {
    return [];
  }
}

export function saveQueue(items: ReviewItem[]): void {
  const store = storage();
  if (!store) return;
  try {
    store.setItem(REVIEW_STORAGE_KEY, JSON.stringify(items));
  } catch {
    // Storage may be full or disabled; the page keeps working for this session.
  }
}

export function isReviewUnlocked(): boolean {
  const store = storage();
  return store ? store.getItem(REVIEW_UNLOCK_KEY) === "1" : false;
}

export function unlockReview(passphrase: string): boolean {
  if (passphrase.trim() !== REVIEW_PASSPHRASE) return false;
  const store = storage();
  try {
    store?.setItem(REVIEW_UNLOCK_KEY, "1");
  } catch {
    // Unlocked for this render only.
  }
  return true;
}

export function lockReview(): void {
  try {
    storage()?.removeItem(REVIEW_UNLOCK_KEY);
  } catch {
    // Nothing to clear.
  }
}

export function draftFromItem(item: ReviewItem): DonationDraft {
  return {
    word: item.word,
    dialect: item.dialect,
    description: item.description,
    donor: item.donor,
    fileName: item.fileName,
  };
}

export function addToQueue(items: ReviewItem[], item: ReviewItem): ReviewItem[] {
  const next = items.filter((existing) => existing.id !== item.id);
  return [item, ...next];
}

export function setItemStatus(items: ReviewItem[], id: string, status: ReviewStatus, now = new Date()): ReviewItem[] {
  return items.map((item) =>
    item.id === id ? { ...item, status, decidedAt: status === "pending" ? undefined : now.toISOString() } : item,
  );
}

export function removeRejected(items: ReviewItem[]): ReviewItem[] {
  return items.filter((item) => item.status !== "rejected");
}

/** Approved donations in catalog shape; entries without a usable link are skipped. */
export function approvedEntries(items: ReviewItem[]): SignEntry[] {
  return items
    .filter((item) => item.status === "approved" && item.videoUrl.trim())
    .map((item) => buildDonatedEntry(draftFromItem(item), item.videoUrl));
}
