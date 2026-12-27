export interface SignEntry {
  id: string;
  title: string;
  english: string;
  category: string;
  description: string;
  pageUrl: string;
  videoUrl: string;
  posterUrl: string;
  source: string;
}

export function normalizeSignQuery(value: string): string {
  return value
    .normalize("NFKC")
    .toLocaleLowerCase("ar")
    .replace(/[\u064B-\u065F\u0670\u0640]/g, "")
    .replace(/[أإآٱ]/g, "ا")
    .replace(/[ىئ]/g, "ي")
    .replace(/ة/g, "ه")
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/** Drop the Arabic definite article so "السلام" and "سلام" compare equal. */
function stripArticle(token: string): string {
  if (token.length > 3 && token.startsWith("ال")) return token.slice(2);
  return token;
}

function tokenize(value: string): string[] {
  return normalizeSignQuery(value)
    .split(" ")
    .filter(Boolean)
    .map(stripArticle);
}

/**
 * Does one query token match one field token?
 * The last query token may match as a prefix ("مدرس" -> "مدرسه"), earlier tokens must match whole.
 */
function tokenMatches(queryToken: string, fieldToken: string, allowPrefix: boolean): boolean {
  if (fieldToken === queryToken) return true;
  return allowPrefix && queryToken.length >= 2 && fieldToken.startsWith(queryToken);
}

/** Every query token must match somewhere in `fieldTokens`. */
function matchesAll(queryTokens: string[], fieldTokens: string[]): boolean {
  return queryTokens.every((queryToken, index) => {
    const allowPrefix = index === queryTokens.length - 1;
    return fieldTokens.some((fieldToken) => tokenMatches(queryToken, fieldToken, allowPrefix));
  });
}

/**
 * Search the dictionary on whole words of the title, the English name and the category.
 * The description is never searched — it is long prose and used to produce matches inside
 * unrelated words ("سلام" inside "الإسلام").
 *
 * Ranking: exact title > title starts with the query > every word present in the title >
 * English name > category. Shorter titles win ties so "ماء" beats "ماء زمزم".
 */
export function searchSignEntries(entries: SignEntry[], query: string, limit = 16): SignEntry[] {
  const normalizedQuery = normalizeSignQuery(query);
  if (!normalizedQuery) return [];
  const queryTokens = normalizedQuery.split(" ").filter(Boolean).map(stripArticle);
  if (queryTokens.length === 0) return [];

  const scored: Array<{ entry: SignEntry; score: number }> = [];
  for (const entry of entries) {
    const title = normalizeSignQuery(entry.title);
    const titleTokens = tokenize(entry.title);
    const englishTokens = tokenize(entry.english);
    const categoryTokens = tokenize(entry.category);

    const inTitle = matchesAll(queryTokens, titleTokens);
    const inEnglish = matchesAll(queryTokens, englishTokens);
    const inCategory = matchesAll(queryTokens, categoryTokens);
    if (!inTitle && !inEnglish && !inCategory) continue;

    let score = 0;
    if (title === normalizedQuery) score = 100;
    else if (inTitle && title.startsWith(normalizedQuery)) score = 60;
    else if (inTitle) score = 40;
    else if (inEnglish) score = 25;
    else score = 10;
    // Prefer the shortest matching title ("ماء" over "ماء زمزم").
    if (inTitle) score += Math.max(0, 5 - Math.floor(title.length / 8));
    scored.push({ entry, score });
  }

  if (scored.length === 0) {
    // One fallback only, and only on titles: a query fragment inside a title.
    const fragment = normalizedQuery.replace(/\s+/g, "");
    const loose = entries.filter((entry) => normalizeSignQuery(entry.title).replace(/\s+/g, "").includes(fragment));
    return loose.slice(0, limit);
  }

  return scored
    .sort((a, b) => b.score - a.score || a.entry.title.length - b.entry.title.length
      || a.entry.title.localeCompare(b.entry.title, "ar"))
    .slice(0, limit)
    .map(({ entry }) => entry);
}
