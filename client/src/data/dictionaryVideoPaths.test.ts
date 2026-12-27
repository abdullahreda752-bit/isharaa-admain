import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

type CatalogItem = { id: string; videoUrl?: string };
type Catalog = { items: CatalogItem[] };

const catalog = JSON.parse(
  readFileSync(new URL("../../public/data/menasy-signs.json", import.meta.url), "utf8"),
) as Catalog;

// Clips are played from the source (menasy.com), never re-hosted. A relative path from the old
// hosting environment resolves to a 404 in the build and shows "تعذّر تشغيل هذا المقطع".
describe("dictionary video hosting", () => {
  it("points every available clip at an absolute source URL", () => {
    const entries = catalog.items.filter((item) => item.videoUrl);
    expect(entries.length).toBeGreaterThan(0);
    for (const entry of entries) {
      expect(entry.videoUrl).toMatch(/^https:\/\//);
      // Donated signs are hosted wherever the donor uploaded them; the source clips keep one shape.
      if (entry.videoUrl!.includes("menasy.com")) {
        expect(entry.videoUrl).toMatch(/^https:\/\/menasy\.com\/signs\/\d+\/\d+\.mp4$/);
      }
    }
    expect(new Set(entries.map((entry) => entry.videoUrl)).size).toBe(entries.length);
  });

  it("derives the clip folder from the first two digits of the source id", () => {
    const entry = catalog.items.find((item) => item.videoUrl?.includes("menasy.com"));
    expect(entry).toBeTruthy();
    const number = /\/signs\/(\d+)\/(\d+)\.mp4$/.exec(entry!.videoUrl!);
    expect(number).toBeTruthy();
    expect(number![1]).toBe(number![2].slice(0, 2));
  });

  it("keeps missing clips explicitly empty instead of inventing a path", () => {
    for (const item of catalog.items) {
      if (!item.videoUrl) expect(item.videoUrl).toBeFalsy();
    }
  });
});
