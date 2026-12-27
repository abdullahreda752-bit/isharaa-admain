// Build-time guard: every clip in the sign dictionary must point at an absolute https URL on
// the source host. A relative path from an old hosting environment silently 404s in the build,
// which is exactly what broke the dictionary player before.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const catalogPath = path.join(root, "client", "public", "data", "menasy-signs.json");
const catalog = JSON.parse(readFileSync(catalogPath, "utf8"));

const problems = [];
let withVideo = 0;
for (const item of catalog.items ?? []) {
  const url = item.videoUrl ?? "";
  if (!url) continue;
  withVideo += 1;
  if (!url.startsWith("https://")) problems.push(`${item.id}: not absolute (${url})`);
  // Menasy clips have exactly one address shape; donated signs come from wherever the donor
  // uploaded them, so only the absolute-https rule applies to those.
  else if (url.includes("menasy.com") && !/^https:\/\/menasy\.com\/signs\/\d+\/\d+\.mp4$/.test(url)) {
    problems.push(`${item.id}: unexpected shape (${url})`);
  }
}

if (withVideo === 0) problems.push("no clip has a videoUrl");

if (problems.length) {
  console.error(`catalog check failed: ${problems.length} bad videoUrl(s)`);
  for (const problem of problems.slice(0, 10)) console.error("  " + problem);
  process.exit(1);
}
console.log(`catalog check ok: ${withVideo} absolute video URLs of ${catalog.items.length} entries`);
