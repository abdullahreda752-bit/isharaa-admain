import { describe, expect, it } from "vitest";
import {
  buildDonatedEntry,
  buildDonationMessage,
  buildWhatsAppUrl,
  decodeSubmissionCode,
  donatedEntryId,
  encodeSubmissionCode,
  extractSubmissionCode,
  fileExtensionForMime,
  isAcceptableVideoUrl,
  mergeApprovedIntoCatalog,
  pickRecorderMimeType,
  sanitizeFileName,
  toPlayableVideoUrl,
  type CatalogLike,
  type DonationDraft,
} from "./donation";
import type { SignEntry } from "./signDictionary";

const draft: DonationDraft = {
  word: "ماء زمزم",
  dialect: "egyptian",
  description: "اليد بتدور حوالين الكوب",
  donor: "سارة",
  fileName: "ماء-زمزم.webm",
};

const entry = (id: string, title: string, videoUrl: string): SignEntry => ({
  id,
  title,
  english: "",
  category: "الغذاء",
  description: "",
  pageUrl: videoUrl,
  videoUrl,
  posterUrl: "",
  source: "menasy",
});

describe("donation file naming", () => {
  it("names the clip after the sign so it arrives labelled on WhatsApp", () => {
    expect(sanitizeFileName("ماء زمزم")).toBe("ماء-زمزم.webm");
    expect(sanitizeFileName("ماء زمزم", "mp4")).toBe("ماء-زمزم.mp4");
  });

  it("strips characters a file name cannot carry", () => {
    expect(sanitizeFileName("a/b:c*d")).toBe("a-b-c-d.webm");
    expect(sanitizeFileName("   ")).toBe("ishara-sign.webm");
  });

  it("picks the extension from the recorded container", () => {
    expect(fileExtensionForMime("video/mp4")).toBe("mp4");
    expect(fileExtensionForMime("video/webm;codecs=vp9")).toBe("webm");
  });

  it("prefers a supported recorder container and falls back to the browser default", () => {
    expect(pickRecorderMimeType((type) => type === "video/webm")).toBe("video/webm");
    expect(pickRecorderMimeType((type) => type.startsWith("video/webm;codecs=vp9"))).toBe("video/webm;codecs=vp9");
    expect(pickRecorderMimeType(() => false)).toBe("");
  });
});

describe("donation message", () => {
  it("carries the word, dialect, description, donor and the send code", () => {
    const message = buildDonationMessage(draft, "ABC123");
    expect(message).toContain("الكلمة: ماء زمزم");
    expect(message).toContain("اللهجة: العربية (المصرية)");
    expect(message).toContain("الوصف: اليد بتدور حوالين الكوب");
    expect(message).toContain("اسم المتبرع: سارة");
    expect(message).toContain("اسم الفيديو: ماء-زمزم.webm");
    expect(message).toContain("كود الإرسال: ABC123");
  });

  it("leaves out optional lines that were not filled in", () => {
    const message = buildDonationMessage({ ...draft, description: "", donor: "" }, "ABC123");
    expect(message).not.toContain("الوصف:");
    expect(message).not.toContain("اسم المتبرع:");
  });

  it("opens Abdullah's WhatsApp with the message prefilled", () => {
    const url = buildWhatsAppUrl("الكلمة: ماء");
    expect(url.startsWith("https://wa.me/201211290968?text=")).toBe(true);
    expect(decodeURIComponent(url.split("text=")[1])).toBe("الكلمة: ماء");
  });
});

describe("submission code", () => {
  it("round-trips the submission", () => {
    expect(decodeSubmissionCode(encodeSubmissionCode(draft))).toEqual(draft);
  });

  it("reads the code out of the whole WhatsApp message", () => {
    const code = encodeSubmissionCode(draft);
    const message = buildDonationMessage(draft, code);
    expect(extractSubmissionCode(message)).toBe(code);
    expect(decodeSubmissionCode(message)).toEqual(draft);
  });

  it("accepts a pasted JSON payload as well", () => {
    const json = JSON.stringify({ v: 1, w: "شكرا", d: "saudi", q: "", n: "", f: "شكرا.webm" });
    expect(decodeSubmissionCode(json)?.word).toBe("شكرا");
  });

  it("rejects anything that is not a submission", () => {
    expect(decodeSubmissionCode("")).toBeNull();
    expect(decodeSubmissionCode("كلام عشوائي")).toBeNull();
    expect(decodeSubmissionCode(btoa(JSON.stringify({ w: "x" })))).toBeNull();
  });
});

describe("donated entry", () => {
  it("uses the same shape as the Menasy catalog", () => {
    const donated = buildDonatedEntry(draft, "https://drive.google.com/file/d/abc/view");
    expect(Object.keys(donated).sort()).toEqual(
      ["category", "description", "english", "id", "pageUrl", "posterUrl", "source", "title", "videoUrl"].sort(),
    );
    expect(donated.title).toBe("ماء زمزم");
    expect(donated.videoUrl).toBe("https://drive.google.com/file/d/abc/view");
    expect(donated.source).toContain("سارة");
  });

  it("gives the same submission the same id and different words different ids", () => {
    expect(donatedEntryId(draft)).toBe(donatedEntryId({ ...draft }));
    expect(donatedEntryId(draft)).not.toBe(donatedEntryId({ ...draft, word: "شكرا" }));
    expect(donatedEntryId(draft)).toMatch(/^donated-/);
  });

  it("turns a Drive or Dropbox share page into an address the player can stream", () => {
    expect(toPlayableVideoUrl("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing"))
      .toBe("https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOp");
    expect(toPlayableVideoUrl("https://www.dropbox.com/s/abc123/water.mp4?dl=0"))
      .toBe("https://www.dropbox.com/s/abc123/water.mp4?raw=1");
    expect(toPlayableVideoUrl("https://cdn.example.com/signs/water.mp4"))
      .toBe("https://cdn.example.com/signs/water.mp4");
  });

  it("keeps the share link for opening and the direct link for playing", () => {
    const donated = buildDonatedEntry(draft, "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view");
    expect(donated.pageUrl).toBe("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view");
    expect(donated.videoUrl).toBe("https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOp");
  });

  it("only accepts http(s) links with a real host", () => {
    expect(isAcceptableVideoUrl("https://drive.google.com/x")).toBe(true);
    expect(isAcceptableVideoUrl("javascript:alert(1)")).toBe(false);
    expect(isAcceptableVideoUrl("ftp://example.com/a.mp4")).toBe(false);
    expect(isAcceptableVideoUrl("https://localhost")).toBe(false);
  });
});

describe("merging approved donations into the catalog", () => {
  const catalog: CatalogLike = {
    sourceName: "القاموس",
    count: 2,
    sourcePageCount: 2,
    directVideoCount: 1,
    pagesWithoutDirectVideo: 1,
    items: [entry("a", "ماء", "https://menasy.com/signs/02/02057.mp4"), entry("b", "شمس", "")],
  };

  it("adds the entry and keeps the counts the dictionary shows", () => {
    const donated = buildDonatedEntry(draft, "https://drive.google.com/file/d/abc/view");
    const merged = mergeApprovedIntoCatalog(catalog, [donated]);
    expect(merged.items).toHaveLength(3);
    expect(merged.count).toBe(3);
    expect(merged.sourcePageCount).toBe(3);
    expect(merged.directVideoCount).toBe(2);
    expect(merged.pagesWithoutDirectVideo).toBe(1);
  });

  it("replaces instead of duplicating the same donation", () => {
    const donated = buildDonatedEntry(draft, "https://drive.google.com/file/d/abc/view");
    const merged = mergeApprovedIntoCatalog(catalog, [donated, donated]);
    expect(merged.items).toHaveLength(3);
  });

  it("keeps the rest of the catalog untouched", () => {
    const merged = mergeApprovedIntoCatalog(catalog, []);
    expect(merged.items).toEqual(catalog.items);
    expect(merged.sourceName).toBe("القاموس");
  });
});
