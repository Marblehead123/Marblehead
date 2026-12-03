import asyncio
import datetime
import email.utils
import html
import json
import os
import pathlib
import subprocess
import tempfile
import time
import edge_tts
import feedparser
from google import genai

FEEDS = {
    "National News": [
        "https://feeds.npr.org/1001/rss.xml",
        "https://www.pbs.org/newshour/feeds/rss/headlines",
    ],
    "Duluth, Gwinnett & Atlanta Local": [
        "https://news.google.com/rss/search?q=Duluth+GA+OR+Gwinnett+County+when:1d&hl=en-US&gl=US&ceid=US:en",
        "https://canopyatlanta.org/feed",
    ],
    "Tech & Science": [
        "https://feeds.arstechnica.com/arstechnica/index",
        "https://www.theverge.com/rss/index.xml",
    ],
    "Golf": [
        "https://golf.com/feed/",
        "https://www.espn.com/espn/rss/golf/news",
    ],
    "Duluth / North Georgia Weather": [
        "https://news.google.com/rss/search?q=Duluth+GA+OR+Atlanta+weather+forecast+when:1d&hl=en-US&gl=US&ceid=US:en",
    ],
}

VOICES = {
    "A": "en-US-AndrewNeural",
    "B": "en-US-AvaNeural",
}

DOCS_DIR = pathlib.Path("docs")
EPISODES_DIR = DOCS_DIR / "episodes"
EPISODES_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = os.environ["PODCAST_BASE_URL"].rstrip("/")


def collect_news() -> str:
    cutoff = time.time() - 86400
    sections = []
    for beat, urls in FEEDS.items():
        items = []
        for url in urls:
            parsed = feedparser.parse(url)
            picked = 0
            for entry in parsed.entries:
                published = entry.get("published_parsed") or entry.get("updated_parsed")
                if published and time.mktime(published) < cutoff:
                    continue
                title = entry.get("title", "").strip()
                summary = entry.get("summary", "").strip()[:350]
                if title:
                    items.append(f"- {title}: {summary}")
                    picked += 1
                if picked >= 2:
                    break
        if items:
            sections.append(f"## {beat}\n" + "\n".join(items))
    return "\n\n".join(sections)


def generate_script(digest: str, today: str) -> list[dict]:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""You are writing a lively, analytical 8-to-10-minute morning news podcast script for {today}.
There are two hosts:
- Speaker "A" (Alex): Lead news analyst who breaks down the big picture.
- Speaker "B" (Maya): Sharp, curious co-host who asks follow-up questions, adds perspective, and connects dots.

Cover all five sections from the news digest below in order:
1. Quick Welcome & Duluth/North Georgia Weather Check
2. National Headlines Deep Dive
3. Duluth, Gwinnett & Atlanta Local Update
4. Tech & Science
5. Golf Wrap-Up & Sign-Off

Rules:
- Aim for 30 to 38 back-and-forth turns totaling roughly 1,350 to 1,500 words (about 8-10 minutes spoken).
- Write natural spoken English only—no markdown, no asterisks, no stage directions, no bracketed sound effects.
- Return ONLY a JSON array of objects, each with "speaker" ("A" or "B") and "text".

News digest:
{digest}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    data = json.loads(response.text)
    if isinstance(data, dict):
        for val in data.values():
            if isinstance(val, list):
                return val
    return data


async def render_audio(turns: list[dict], target: pathlib.Path):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        part_files = []
        for idx, turn in enumerate(turns):
            speaker = str(turn.get("speaker", "A")).strip().upper()
            text = str(turn.get("text", "")).strip()
            if not text:
                continue
            voice = VOICES.get(speaker, VOICES["A"])
            part = tmp_dir / f"part_{idx:03d}.mp3"
            for attempt in range(3):
                try:
                    await edge_tts.Communicate(text, voice).save(str(part))
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(2)
            part_files.append(part)

        concat_file = tmp_dir / "concat.txt"
        concat_file.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in part_files),
            encoding="utf-8",
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                str(target),
            ],
            check=True,
        )


def build_rss():
    mp3s = sorted(EPISODES_DIR.glob("*.mp3"), reverse=True)
    for old in mp3s[14:]:
        old.unlink()
    mp3s = mp3s[:14]

    items_xml = []
    for mp3 in mp3s:
        date_str = mp3.stem
        dt = datetime.datetime.strptime(date_str, "%Y-%m-%d").replace(
            hour=11, tzinfo=datetime.timezone.utc
        )
        pub_date = email.utils.format_datetime(dt)
        size = mp3.stat().st_size
        ep_url = f"{BASE_URL}/episodes/{mp3.name}"
        items_xml.append(f"""    <item>
      <title>Daily Deep Dive - {html.escape(date_str)}</title>
      <description>Your curated national, Duluth/Atlanta, tech, golf, and local weather briefing for {html.escape(date_str)}.</description>
      <enclosure url="{ep_url}" length="{size}" type="audio/mpeg" />
      <guid isPermaLink="false">daily-brief-{date_str}</guid>
      <pubDate>{pub_date}</pubDate>
    </item>""")

    rss = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>My Daily News Deep Dive</title>
    <link>{BASE_URL}</link>
    <language>en-us</language>
    <description>Automated two-host daily briefing covering national news, Duluth/Atlanta local news, tech, golf, and weather.</description>
    <itunes:author>Alex &amp; Maya</itunes:author>
    <itunes:explicit>false</itunes:explicit>
    <itunes:category text="News" />
{chr(10).join(items_xml)}
  </channel>
</rss>
"""
    (DOCS_DIR / "feed.xml").write_text(rss, encoding="utf-8")


def main():
    today = datetime.date.today().isoformat()
    digest = collect_news()
    if not digest:
        raise RuntimeError("No news items fetched.")
    turns = generate_script(digest, today)
    target = EPISODES_DIR / f"{today}.mp3"
    asyncio.run(render_audio(turns, target))
    build_rss()
    print(f"Published {target} ({len(turns)} turns)")


if __name__ == "__main__":
    main()
