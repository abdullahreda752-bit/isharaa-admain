import { DIALECT_LABELS, isDialect, type Dialect } from "./dialect";
import type { SignEntry } from "./signDictionary";

/** Abdullah's WhatsApp number, in international form without "+" (what wa.me expects). */
export const DONATION_WHATSAPP_NUMBER = "201211290968";

export const MAX_RECORDING_MS = 5000;
export const COUNTDOWN_SECONDS = 3;

/** The dictionary category donated signs land in once approved. */
export const DONATION_CATEGORY = "تبرعات";

export interface DonationDraft {
  word: string;
  dialect: Dialect;
  description: string;
  donor: string;
  fileName: string;
}

export interface CatalogLike {
  items: SignEntry[];
  count?: number;
  sourcePageCount?: number;
  directVideoCount?: number;
  pagesWithoutDirectVideo?: number;
  [key: string]: unknown;
}

const RECORDER_MIME_CANDIDATES = [
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
  "video/mp4",
];

/** First container the browser can actually record, or "" to let MediaRecorder pick. */
export function pickRecorderMimeType(supported: (mimeType: string) => boolean): string {
  for (const candidate of RECORDER_MIME_CANDIDATES) {
    if (supported(candidate)) return candidate;
  }
  return "";
}

export function fileExtensionForMime(mimeType: string): string {
  return mimeType.toLowerCase().includes("mp4") ? "mp4" : "webm";
}

/**
 * The recorded clip is named after the sign itself ("ماء زمزم" -> "ماء-زمزم.webm") so that when
 * Abdullah receives it on WhatsApp the file already says which sign it is.
 */
export function sanitizeFileName(word: string, extension = "webm"): string {
  const cleaned = word
    .normalize("NFKC")
    .replace(/[\\/:*?"<>|\u0000-\u001F]/g, " ")
    .replace(/\s+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^[-.]+|[-.]+$/g, "")
    .slice(0, 60)
    .replace(/^[-.]+|[-.]+$/g, "");
  return `${cleaned || "ishara-sign"}.${extension}`;
}

export function dialectLabel(dialect: Dialect): string {
  return DIALECT_LABELS[dialect].ar;
}

/** The text that opens in WhatsApp: the sign, its dialect, and the code the review page reads. */
export function buildDonationMessage(draft: DonationDraft, code: string): string {
  const lines = [
    "تبرع بإشارة — إشارة جديدة",
    "",
    `الكلمة: ${draft.word.trim()}`,
    `اللهجة: ${dialectLabel(draft.dialect)}`,
  ];
  if (draft.description.trim()) lines.push(`الوصف: ${draft.description.trim()}`);
  if (draft.donor.trim()) lines.push(`اسم المتبرع: ${draft.donor.trim()}`);
  lines.push(`اسم الفيديو: ${draft.fileName}`);
  lines.push(`كود الإرسال: ${code}`);
  return lines.join("\n");
}

export function buildWhatsAppUrl(text: string, phone = DONATION_WHATSAPP_NUMBER): string {
  return `https://wa.me/${phone}?text=${encodeURIComponent(text)}`;
}

function toBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(value: string): Uint8Array | null {
  const normalized = value.replace(/-/g, "+").replace(/_/g, "/");
  const padded = normalized.padEnd(Math.ceil(normalized.length / 4) * 4, "=");
  try {
    const binary = atob(padded);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
    return bytes;
  } catch {
    return null;
  }
}

/** Short, paste-able code carrying the submission so the review page can rebuild the entry. */
export function encodeSubmissionCode(draft: DonationDraft): string {
  const payload = {
    v: 1,
    w: draft.word.trim(),
    d: draft.dialect,
    q: draft.description.trim(),
    n: draft.donor.trim(),
    f: draft.fileName,
  };
  return toBase64Url(new TextEncoder().encode(JSON.stringify(payload)));
}

/** Pull the code out of whatever Abdullah pastes: the bare code, the whole message, or raw JSON. */
export function extractSubmissionCode(input: string): string {
  const text = input.trim();
  if (!text) return "";
  const labelled = /كود\s*الإرسال\s*:?\s*([A-Za-z0-9_+/=-]{12,})/.exec(text);
  if (labelled) return labelled[1];
  if (text.startsWith("{") && text.endsWith("}")) return text;
  const compact = text.replace(/\s+/g, "");
  if (/^[A-Za-z0-9_-]{12,}$/.test(compact)) return compact;
  return "";
}

export function decodeSubmissionCode(input: string): DonationDraft | null {
  const candidate = extractSubmissionCode(input);
  if (!candidate) return null;
  const bytes = candidate.startsWith("{") ? null : fromBase64Url(candidate);
  const json = bytes ? new TextDecoder().decode(bytes) : candidate;
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;
  const record = parsed as Record<string, unknown>;
  const word = typeof record.w === "string" ? record.w.trim() : "";
  const dialect = record.d;
  const fileName = typeof record.f === "string" ? record.f.trim() : "";
  if (!word || !isDialect(dialect)) return null;
  return {
    word,
    dialect,
    description: typeof record.q === "string" ? record.q.trim() : "",
    donor: typeof record.n === "string" ? record.n.trim() : "",
    fileName: fileName || sanitizeFileName(word),
  };
}

function shortHash(value: string): string {
  let hash = 0x811c9dc5;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(36).slice(0, 6);
}

export function donatedEntryId(draft: DonationDraft): string {
  const slug = draft.word
    .trim()
    .normalize("NFKC")
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 40);
  const seed = `${draft.word.trim()}|${draft.dialect}|${draft.fileName}`;
  return `donated-${slug || "sign"}-${shortHash(seed)}`;
}

/** A donated sign in exactly the shape of the Menasy catalog entries. */
export function buildDonatedEntry(draft: DonationDraft, videoUrl: string): SignEntry {
  const link = videoUrl.trim();
  return {
    id: donatedEntryId(draft),
    title: draft.word.trim(),
    english: "",
    category: DONATION_CATEGORY,
    description: draft.description.trim(),
    pageUrl: link,
    videoUrl: toPlayableVideoUrl(link),
    posterUrl: "",
    source: draft.donor.trim() ? `تبرع من ${draft.donor.trim()}` : "تبرع من أحد الزوار",
  };
}

const DRIVE_FILE_ID = /^https?:\/\/(?:drive|docs)\.google\.com\/(?:file\/d\/|open\?id=|uc\?(?:export=\w+&)?id=)([\w-]{10,})/i;

/**
 * The dictionary plays clips straight in a <video> tag, so a share page (Drive's "view" link,
 * Dropbox's preview page) would show an empty player. Convert the common share links into the
 * direct file address; anything else is left exactly as the reviewer typed it.
 */
export function toPlayableVideoUrl(value: string): string {
  const url = value.trim();
  const drive = DRIVE_FILE_ID.exec(url);
  if (drive) return `https://drive.google.com/uc?export=download&id=${drive[1]}`;
  if (/^https?:\/\/(?:www\.)?dropbox\.com\//i.test(url)) {
    const parsed = new URL(url);
    parsed.searchParams.delete("dl");
    parsed.searchParams.set("raw", "1");
    return parsed.toString();
  }
  return url;
}

export function isAcceptableVideoUrl(value: string): boolean {
  const text = value.trim();
  if (!/^https?:\/\//i.test(text)) return false;
  try {
    const url = new URL(text);
    return Boolean(url.hostname) && url.hostname.includes(".");
  } catch {
    return false;
  }
}

/** Merge approved donations into the catalog and keep the counts the dictionary page shows. */
export function mergeApprovedIntoCatalog(catalog: CatalogLike, entries: SignEntry[]): CatalogLike {
  const byId = new Map(catalog.items.map((item) => [item.id, item] as const));
  for (const entry of entries) byId.set(entry.id, entry);
  const items = Array.from(byId.values());
  const withVideo = items.filter((item) => Boolean(item.videoUrl)).length;
  const added = Math.max(0, items.length - catalog.items.length);
  return {
    ...catalog,
    items,
    count: items.length,
    sourcePageCount:
      typeof catalog.sourcePageCount === "number" ? catalog.sourcePageCount + added : catalog.sourcePageCount,
    directVideoCount: withVideo,
    pagesWithoutDirectVideo: items.length - withVideo,
  };
}
