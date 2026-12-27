import { describe, expect, it } from "vitest";
import { normalizeSignQuery, searchSignEntries, type SignEntry } from "./signDictionary";

const base = { pageUrl: "", videoUrl: "", posterUrl: "", source: "" };
const entry = (id: string, title: string, english: string, category: string, description = ""): SignEntry =>
  ({ id, title, english, category, description, ...base });

const entries: SignEntry[] = [
  entry("welcome", "أهلاً وسهلاً", "welcome", "العلاقات الاجتماعية", "إشارة ترحيب"),
  entry("water", "ماء", "water", "الغذاء"),
  entry("mother", "أم", "mother", "العائلة"),
];

// The cases reported from the live dictionary, with the prose that used to cause false hits.
const live: SignEntry[] = [
  entry("zero", "0 - صفر", "zero", "الأرقام", "تُرفع اليد اليمنى وباطنها نحو الجسم بالإبهام"),
  entry("father", "أب", "father", "العائلة", "إشارة الأب"),
  entry("peace", "السلام عليكم", "peace be upon you", "التحيات", "تحية الإسلام"),
  entry("pillars", "أركان الإسلام", "pillars of Islam", "الدين", "أركان الإسلام الخمسة"),
  entry("thanks", "شكرا", "thank you", "الآداب", "شكر"),
  entry("water2", "ماء", "water", "الغذاء", "الماء"),
  entry("zamzam", "ماء زمزم", "zamzam water", "الغذاء", "ماء زمزم"),
  entry("essra", "إسراء ومعراج", "isra and miraj", "الدين", "رحلة الإسراء والمعراج"),
];

describe("sign dictionary search", () => {
  it("normalizes Arabic hamza, diacritics, and spacing", () => {
    expect(normalizeSignQuery("  أَهْلًا   وسهلًا ")).toBe("اهلا وسهلا");
  });

  it("ranks exact Arabic matches before partial matches", () => {
    expect(searchSignEntries(entries, "ماء").map((e) => e.id)).toEqual(["water"]);
  });

  it("finds the source's English synonym", () => {
    expect(searchSignEntries(entries, "welcome").map((e) => e.id)).toEqual(["welcome"]);
  });

  it("returns no unrelated results and does not list results for an empty search", () => {
    expect(searchSignEntries(entries, "")).toEqual([]);
    expect(searchSignEntries(entries, "غير موجود")).toEqual([]);
  });

  it("puts the exact word first: ماء -> ماء", () => {
    expect(searchSignEntries(live, "ماء")[0]?.title).toBe("ماء");
  });

  it("finds السلام عليكم for سلام, not أركان الإسلام", () => {
    const titles = searchSignEntries(live, "سلام").map((e) => e.title);
    expect(titles[0]).toBe("السلام عليكم");
    expect(titles).not.toContain("أركان الإسلام");
  });

  it("finds شكرا and does not match it inside other prose", () => {
    expect(searchSignEntries(live, "شكرا")[0]?.title).toBe("شكرا");
  });

  it("never matches اب inside بالإبهام (0 - صفر must not appear)", () => {
    const titles = searchSignEntries(live, "اب").map((e) => e.title);
    expect(titles).not.toContain("0 - صفر");
    expect(titles[0]).toBe("أب");
  });

  it("does not search the description field", () => {
    expect(searchSignEntries(live, "بالإبهام")).toEqual([]);
    expect(searchSignEntries(live, "الخمسة")).toEqual([]);
  });

  it("allows a prefix on the last query word only", () => {
    expect(searchSignEntries(live, "زمز").map((e) => e.title)).toContain("ماء زمزم");
    expect(searchSignEntries(live, "ماء زم").map((e) => e.title)).toContain("ماء زمزم");
  });
});
