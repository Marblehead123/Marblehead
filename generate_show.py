import datetime
import email.utils
import html
import json
import os
import pathlib
import re
import subprocess
import tempfile
import time
import feedparser
import numpy as np
import soundfile as sf
from google import genai
from kokoro_onnx import Kokoro

# 1. Add, remove, or reorder topics here—the hosts automatically follow this list.
FEEDS = {
    "Duluth / North Georgia Weather": [
        "https://news.google.com/rss/search?q=Duluth+GA+OR+Atlanta+weather+forecast+when:1d&hl=en-US&gl=US&ceid=US:en",
    ],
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
}

# 2. General angles you like (keep non-sensitive since this repo is public).
LISTENER_PREFERENCES = (
    "Focus on practical takeaways, North Georgia weekend weather, PGA Tour and golf gear "
    "rather than general team sports, and interesting tech or travel angles. Skip celebrity gossip."
)

# 3. Host voices (Kokoro v1.0).
VOICES = {
    "A": "am_fenrir",
    "B": "af_bella",
}

# 4. Local names or words to fix phonetically before speaking.
PRONUNCIATIONS = {
    "Duluth": "de looth",
    "Gwinnett": "Gwin-ett",
}

DOCS_DIR = pathlib.Path("docs")
EPISODES_DIR = DOCS_DIR / "episodes"
EPISODES_DIR.mkdir(parents=True, exist_ok=True)
LAST_EPISODE_FILE = DOCS_DIR / "last_episode.txt"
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


def load_last_episode() -> str:
    if LAST_EPISODE_FILE.exists():
        return LAST_EPISODE_FILE.read_text(encoding="utf-8").strip()
    return "None yet (this is the first tracked episode)."


def generate_script(digest: str, today: str) -> tuple[list[dict], str]:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    section_names = "\n".join(f"- {name}" for name in FEEDS.keys())
    previous = load_last_episode()

    prompt = f"""You are writing a relaxed, sharp 8-to-10-minute morning podcast for {today} between two friends talking over coffee—NOT stiff news anchors reading a teleprompter.
- Speaker "A" (Alex): Thoughtful, laid-back analyst who explains why a story actually matters.
- Speaker "B" (Maya): Curious, witty co-host who reacts naturally, pushes back gently, and connects dots.

Listener preferences:
{LISTENER_PREFERENCES}

What you covered in the previous episode:
{previous}

Continuity rule:
- Do NOT repeat stories from the previous episode unless there is a genuine new development. If there is an update, briefly acknowledge you talked about it last time.

Open with a warm, casual hello, then weave through every section in the news digest below in order, and wrap up with a quick parting thought.
Expected sections:
{section_names}

Style rules (important for natural-sounding speech):
- Aim for 34 to 42 turns totaling roughly 1,300 to 1,450 words.
- Mix short 1-sentence reactions ("Wait, really?", "Yeah, and here's the catch...") with 2-to-3-sentence explanations so it feels like real back-and-forth banter.
- Always use natural contractions ("don't", "it's", "that's", "here's").
- Never use stiff transitions like "Moving on to our next topic" or "In other news"—transition naturally between stories.
- Write plain spoken English only: no markdown, no asterisks, no bullet points, no stage directions, no bracketed cues.
- Return ONLY a JSON object with two keys:
  - "recap": a 3-to-4-sentence summary of the specific stories covered today (for tomorrow's continuity).
  - "turns": an array of objects, each with "speaker" ("A" or "B") and "text".

News digest:
{digest}
"""
    response = None
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            break
        except Exception as err:
            if attempt == 3:
                raise
            wait = 15 * (attempt + 1)
            print(f"Gemini temporary error ({err}); retrying in {wait}s...")
            time.sleep(wait)

    data = json.loads(response.text)
    if isinstance(data, dict):
        recap = str(data.get("recap", "")).strip()
        turns = data.get("turns") or next(
            (v for v in data.values() if isinstance(v, list)), []
        )
        return turns, recap
    return data, ""


def apply_pronunciations(text: str) -> str:
    for word, phonetic in PRONUNCIATIONS.items():
        text = re.sub(rf"\b{re.escape(word)}\b", phonetic, text, flags=re.IGNORECASE)
    return text


def chunk_text(text: str, max_chars: int = 280) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def render_audio(turns: list[dict], target: pathlib.Path):
    kokoro = Kokoro("/tmp/kokoro-v1.0.onnx", "/tmp/voices-v1.0.bin")
    sample_rate = 24000
    segments = []
    short_pause = np.zeros(int(sample_rate * 0.10), dtype=np.float32)
    turn_pause = np.zeros(int(sample_rate * 0.28), dtype=np.float32)

    for turn in turns:
        speaker = str(turn.get("speaker", "A")).strip().upper()
        text = apply_pronunciations(str(turn.get("text", "")).strip())
        if not text:
            continue
        voice = VOICES.get(speaker, VOICES["A"])
        for chunk in chunk_text(text):
            samples, sample_rate = kokoro.create(
                chunk, voice=voice, speed=0.97, lang="en-us"
            )
            segments.append(samples.astype(np.float32))
            segments.append(short_pause)
        segments.append(turn_pause)

    full_audio = np.concatenate(segments)
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = pathlib.Path(tmp) / "episode.wav"
        sf.write(str(wav_path), full_audio, sample_rate)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(wav_path),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "128k",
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
      <description>Your curated daily deep dive for {html.escape(date_str)}.</description>
      <enclosure url="{ep_url}" length="{size}" type="audio/mpeg" />
      <guid isPermaLink="false">daily-brief-{date_str}-v4</guid>
      <pubDate>{pub_date}</pubDate>
    </item>""")

    rss = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>My Daily News Deep Dive</title>
    <link>{BASE_URL}</link>
    <language>en-us</language>
    <description>Automated two-host daily news briefing.</description>
    <itunes:author>Alex &amp; Maya</itunes:author>
    <itunes:image href="{BASE_URL}/COVER.jpg" />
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
    turns, recap = generate_script(digest, today)
    target = EPISODES_DIR / f"{today}.mp3"
    render_audio(turns, target)
    if recap:
        LAST_EPISODE_FILE.write_text(f"Date: {today}\n{recap}\n", encoding="utf-8")
    build_rss()
    print(f"Published {target} ({len(turns)} turns)")


if __name__ == "__main__":
    main()
