import datetime
import email.utils
import html
import os
import pathlib
import shutil
import time
import feedparser
from podcastfy.client import generate_podcast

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
    <itunes:author>AI Morning Hosts</itunes:author>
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

    config = {
        "word_count": 1400,
        "conversation_style": ["engaging", "analytical", "conversational"],
        "roles_person1": "lead news analyst",
        "roles_person2": "curious co-host who asks sharp follow-up questions",
        "dialogue_structure": [
            "Quick Welcome & Weather Check",
            "National Headlines Deep Dive",
            "Duluth, Gwinnett & Atlanta Local Update",
            "Tech, Science & Golf Wrap-Up",
            "Closing Takeaway",
        ],
        "podcast_name": "My Daily News Deep Dive",
        "output_language": "English",
        "creativity": 0.7,
    }

    audio_path = generate_podcast(
        text=digest,
        tts_model="edge",
        conversation_config=config,
    )
    target = EPISODES_DIR / f"{today}.mp3"
    shutil.copy(audio_path, target)
    build_rss()
    print(f"Published {target}")


if __name__ == "__main__":
    main()

