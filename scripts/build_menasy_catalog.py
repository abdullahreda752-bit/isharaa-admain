#!/usr/bin/env python3
"""Build a searchable metadata index for public Menasy sign pages.

Videos are referenced at their original Menasy URLs; this script never downloads video files.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://menasy.com"
SITEMAP_URL = f"{BASE}/sitemap.xml"
OUTPUT = Path(__file__).resolve().parents[1] / "client/public/data/menasy-signs.json"
VIDEO_RE = re.compile(r"(?:https?://menasy\.com)?(/signs/\d+/\d+\.mp4(?:\?[^\"'<> ]*)?)", re.I)
POSTER_RE = re.compile(r"(?:https?://menasy\.com)?(/signs/\d+/\d+\.video-poster\.webp(?:\?[^\"'<> ]*)?)", re.I)
# Old hosted copies were named /manus-storage/public/<5-digit id>_<hash>.mp4; the same clip
# lives on the source as https://menasy.com/signs/<first two digits>/<id>.mp4
MANUS_RE = re.compile(r"/manus-storage/public/(\d{4,6})_[0-9A-Za-z]+\.mp4")
LEGACY_POSTER_RE = re.compile(r"(?:https?://menasy\.com)?(/signs/\d+/[a-z0-9-]+\.poster-v2\.webp(?:\?[^\"'<> ]*)?)", re.I)


def get(url: str, attempts: int = 3) -> str:
    headers = {"User-Agent": "IsharaSignDictionaryIndexer/1.0 (public page metadata; original media remains hosted by Menasy)"}
    for attempt in range(attempts):
        try:
            response = requests.get(url, headers=headers, timeout=25)
            response.raise_for_status()
            return response.text
        except requests.RequestException:
            if attempt + 1 == attempts:
                raise
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def direct_video_url(raw: str) -> str:
    """Absolute source URL for a clip; empty when the page has no direct video."""
    if not raw:
        return ""
    legacy = MANUS_RE.search(raw)
    if legacy:
        number = legacy.group(1)
        return f"{BASE}/signs/{number[:2]}/{number}.mp4"
    if re.match(r"^(?:https?://menasy\.com)?/signs/\d+/\d+\.mp4", raw, re.I):
        return urljoin(BASE, raw)
    return ""


def scrape(url: str) -> dict:
    html = get(url)
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else ""
    if not title:
        return {"url": url, "error": "missing title"}

    english = ""
    # Open Graph titles contain the Arabic lemma and its English equivalent.
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        parts = re.split(r"\s+[—–|]\s+", og_title["content"], maxsplit=1)
        if len(parts) > 1:
            english = parts[-1].strip()

    description_node = soup.find("meta", attrs={"name": "description"})
    description = description_node.get("content", "").strip() if description_node else ""
    category = ""
    for category_link in soup.select("a[href*='/categories/']"):
        href = category_link.get("href", "")
        if re.fullmatch(r"/categories/[^/]+/", href):
            category = category_link.get_text(" ", strip=True)
            break

    video_match = VIDEO_RE.search(html)
    poster_match = POSTER_RE.search(html)
    legacy_poster_match = LEGACY_POSTER_RE.search(html)

    slug = url.rstrip("/").split("/")[-1]
    video_url = direct_video_url(video_match.group(1)) if video_match else ""
    poster_url = urljoin(BASE, poster_match.group(1)) if poster_match else (urljoin(BASE, legacy_poster_match.group(1)) if legacy_poster_match else "")
    return {
        "id": slug,
        "title": title,
        "english": english,
        "category": category,
        "description": description,
        "pageUrl": url,
        "videoUrl": video_url,
        "posterUrl": poster_url,
        "source": "القاموس الإشاري العربي للصم — Menasy",
    }


def main() -> int:
    sitemap = ET.fromstring(get(SITEMAP_URL))
    urls = sorted({
        node.text.strip() for node in sitemap.iter()
        if node.tag.endswith("loc") and node.text and "/signs/" in node.text
        and "/en/signs/" not in node.text
    })
    if not urls:
        print("No Arabic sign URLs found in Menasy sitemap", file=sys.stderr)
        return 1
    source_page_count = len(urls)

    items: list[dict] = []
    if "--incremental" in sys.argv and OUTPUT.exists():
        existing = json.loads(OUTPUT.read_text(encoding="utf-8"))
        items = existing.get("items", [])
        known_urls = {item.get("pageUrl") for item in items}
        urls = [url for url in urls if url not in known_urls]
        print(f"Incremental refresh: {len(items)} retained; fetching {len(urls)} not-yet-indexed source pages", flush=True)
    failures: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(scrape, url): url for url in urls}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            url = futures[future]
            try:
                item = future.result()
                if item.get("title"):
                    items.append(item)
            except Exception as exc:  # keep partial successes and report individual failures
                failures.append({"url": url, "reason": str(exc)[:220]})
            if index % 100 == 0 or index == len(urls):
                print(f"Indexed {index}/{len(urls)}; valid={len(items)}; issues={len(failures)}", flush=True)

    items.sort(key=lambda item: (item["title"].casefold(), item["id"]))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": BASE,
        "sourceName": "القاموس الإشاري العربي للصم — Menasy",
        "sourceAbout": f"{BASE}/about/",
        "generatedAt": time.strftime("%Y-%m-%d"),
        "count": len(items),
        "sourcePageCount": source_page_count,
        "directVideoCount": sum(bool(item["videoUrl"]) for item in items),
        "pagesWithoutDirectVideo": sum(not bool(item["videoUrl"]) for item in items),
        "mediaPolicy": "Original Menasy-hosted videos are linked and played from the source; media files are not copied or re-hosted.",
        "items": items,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "sitemapPages": source_page_count, "indexed": len(items), "directVideos": payload["directVideoCount"], "issues": failures[:12], "bytes": OUTPUT.stat().st_size}, ensure_ascii=False, indent=2))
    return 0 if items else 1


if __name__ == "__main__":
    raise SystemExit(main())
