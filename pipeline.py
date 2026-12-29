import asyncio
import glob
import json
import os
import random
import re
import shutil
import subprocess
import textwrap
import time

import edge_tts
import requests
from PIL import Image, ImageDraw, ImageFont
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

try:
    from gtts import gTTS
except Exception:
    gTTS = None

try:
    from google.cloud import texttospeech
except Exception:
    texttospeech = None

CONFIG = json.load(open("config.json", encoding="utf-8"))

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
COVERR_KEY = os.environ.get("COVERR_API_KEY", "").strip()
CLIENT_ID = os.environ["YOUTUBE_CLIENT_ID"]
CLIENT_SECRET = os.environ["YOUTUBE_CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["YOUTUBE_REFRESH_TOKEN"]

DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"
TOPIC = os.environ.get("TOPIC", "").strip()
TOTAL_PARTS_INPUT = int(os.environ.get("TOTAL_PARTS", "0") or "0")
RESET_SERIES = os.environ.get("RESET_SERIES", "false").lower() == "true"

GOOGLE_TTS_CREDENTIALS_JSON = os.environ.get("GOOGLE_TTS_CREDENTIALS", "").strip()
if GOOGLE_TTS_CREDENTIALS_JSON:
    cred_path = "/tmp/tts_credentials.json"
    with open(cred_path, "w", encoding="utf-8") as f:
        f.write(GOOGLE_TTS_CREDENTIALS_JSON)
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = cred_path

STATE_FILE = "series_state.json"
SERIES_DIR = "series_files"
WIDTH, HEIGHT = 1080, 1920
TARGET_FPS = 30

USED_COVERR_KEYS = set()


def run_ffmpeg(cmd):
    print("CMD:", " ".join(cmd))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print("FFMPEG ERROR:\n", res.stderr[-2000:])
        raise RuntimeError("FFmpeg command failed")
    return res


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"active_series": None}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def clean_series_files():
    os.makedirs(SERIES_DIR, exist_ok=True)
    for p in glob.glob(os.path.join(SERIES_DIR, "part_*.mp4")):
        try:
            os.remove(p)
        except Exception:
            pass


def pick_topic():
    if TOPIC and TOPIC.lower() not in ("none", "null"):
        return TOPIC
    return random.choice(CONFIG["default_topics"])


def build_series_plan_prompt(topic, min_parts, max_parts, forced_parts):
    if forced_parts > 0:
        part_rule = f"total_parts MUST be exactly {forced_parts}."
    else:
        part_rule = (
            f"Decide total_parts between {min_parts} and {max_parts} based on how many parts "
            "are genuinely needed to cover this topic completely with practical depth."
        )

    return f"""
You are a YouTube Shorts series planner for channel "{CONFIG['channel_name']}".
Niche: {CONFIG['niche']}.
Topic: {topic}

{part_rule}

The series must give viewers COMPLETE knowledge on the topic across sequential 35-50 second Shorts.
Each part must be self-contained, flow from the previous part, and the last part must wrap up with final checklist + CTA to watch the full compiled video.

STRICT LANGUAGE RULES:
- "series_title": PURE ENGLISH ONLY, catchy, max 60 chars.
- "series_plan": array of exactly total_parts PURE ENGLISH strings (6-10 words each), sequential, covering the full topic.
- "part_title": PURE ENGLISH ONLY, max 60 chars for Part 1.
- "part_summary": PURE ENGLISH, 1 short sentence summary of Part 1.
- "narration": spoken Hinglish (Devanagari Hindi + English technical words) for TTS voiceover.
- "caption": PURE ENGLISH ONLY, 4-8 words, punchy subtitle. NO Hindi/Devanagari/Roman Hindi words.
- "visual_query": MUST be 1-2 simple broad English visual words that exist in stock video libraries like Coverr (examples: "office", "construction", "building", "interior", "architecture", "ceiling", "lighting").
- "description": Hinglish SEO description with hashtags + credit 'Stock footage provided by Coverr'.

Return ONLY valid JSON:
{{
  "total_parts": 0,
  "series_title": "PURE ENGLISH SERIES TITLE",
  "series_plan": ["Part 1 focus...", "Part 2 focus..."],
  "part_title": "PURE ENGLISH PART 1 TITLE",
  "part_summary": "PURE ENGLISH ONE LINE SUMMARY",
  "description": "SEO description",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "scenes": [
    {{
      "narration": "Hinglish narration",
      "caption": "PURE ENGLISH SUBTITLE",
      "visual_query": "office"
    }}
  ]
}}
"""


def build_next_part_prompt(topic, series_title, plan, prev_parts, part_no, total_parts):
    prev_summary = "\n".join(
        f"- Part {p['part']}: {p['title']} — {p.get('summary', '')}"
        for p in prev_parts
    )
    this_focus = plan[part_no - 1] if 0 < part_no <= len(plan) else "Continue series"

    if part_no < total_parts:
        ending = (
            f"This is Part {part_no} of {total_parts}. Do NOT repeat previous parts. "
            f"End with a strong cliffhanger leading into Part {part_no + 1}."
        )
    else:
        ending = (
            f"This is the FINAL part ({part_no} of {total_parts}). Cover remaining points fully, "
            "give final checklist/takeaway, and CTA to watch the full compiled video."
        )

    return f"""
You are writing Part {part_no}/{total_parts} of a sequential YouTube Shorts series.
Channel: "{CONFIG['channel_name']}"
Niche: {CONFIG['niche']}
Topic: {topic}
Series title: {series_title}

Full series plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Focus for THIS part: {this_focus}

Previous parts already done:
{prev_summary}

{ending}

Rules:
- 4 to 5 scenes, each 1-2 short spoken sentences (15-25 words).
- Strictly no repetition from previous parts.
- "narration": spoken Hinglish (Devanagari Hindi + English technical words) for TTS.
- "caption": PURE ENGLISH ONLY, 4-8 words, no Hindi/Roman Hindi words.
- "visual_query": MUST be 1-2 simple broad English visual words that exist in Coverr (examples: "office", "construction", "building", "interior", "architecture", "ceiling", "lighting").
- "part_title": PURE ENGLISH ONLY, max 60 chars.
- "part_summary": PURE ENGLISH one sentence.

Return ONLY valid JSON:
{{
  "total_parts": {total_parts},
  "series_title": "{series_title}",
  "series_plan": {json.dumps(plan, ensure_ascii=False)},
  "part_title": "PURE ENGLISH PART TITLE",
  "part_summary": "PURE ENGLISH ONE LINE SUMMARY",
  "description": "Hinglish SEO description with hashtags and credit 'Stock footage provided by Coverr'",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "scenes": [
    {{
      "narration": "Hinglish narration",
      "caption": "PURE ENGLISH SUBTITLE",
      "visual_query": "office"
    }}
  ]
}}
"""


def extract_text_from_gemini_response(data):
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("No candidates returned from Gemini")
    parts = candidates[0].get("content", {}).get("parts", [])
    if not parts:
        raise RuntimeError("No content parts returned from Gemini")
    return "".join(p["text"] for p in parts if "text" in p).strip()


def sanitize_english_caption(caption, fallback="Commercial Fitout Insight"):
    if not caption:
        return fallback.title()
    cleaned = re.sub(r"[\u0900-\u097F]+", "", caption).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    roman_hindi = r"\b(kaise|karein|mein|aur|ke|ki|ka|ko|se|hai|hone|wale|kyun|kya|kaunsa|kaunse|liye|karna|karte|hota|hoti|hain)\b"
    if re.search(roman_hindi, cleaned, re.I) or len(cleaned) < 3:
        return fallback.title()
    return cleaned


def parse_json_script(text):
    text = re.sub(r"^```json\s*", "", text, flags=re.S)
    text = re.sub(r"^```\s*", "", text, flags=re.S)
    text = re.sub(r"\s*```$", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise RuntimeError(f"Invalid JSON from Gemini: {text[:300]}")
    data = json.loads(m.group(0))
    if not data.get("scenes"):
        raise RuntimeError("No scenes in Gemini output")
    for scene in data["scenes"]:
        scene["caption"] = sanitize_english_caption(
            scene.get("caption", ""),
            scene.get("visual_query", "Fitout Insight")
        )
    data["series_title"] = sanitize_english_caption(
        data.get("series_title", ""), "Commercial Fitout Series"
    ).upper()
    data["part_title"] = sanitize_english_caption(
        data.get("part_title", ""), "Fitout Insights"
    ).upper()
    return data


def get_model_list():
    models = [CONFIG["gemini_model"]] + CONFIG.get("gemini_models", [])
    return list(dict.fromkeys(models))


def call_gemini_prompt(prompt):
    models = get_model_list()
    max_retries = int(CONFIG.get("max_retries_per_model", 3))
    max_tokens = int(CONFIG.get("max_output_tokens", 8192))
    thinking_level = CONFIG.get("thinking_level", "MINIMAL")

    response_schema = {
        "type": "object",
        "properties": {
            "total_parts": {"type": "integer"},
            "series_title": {"type": "string"},
            "series_plan": {"type": "array", "items": {"type": "string"}},
            "part_title": {"type": "string"},
            "part_summary": {"type": "string"},
            "description": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "scenes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "narration": {"type": "string"},
                        "caption": {"type": "string"},
                        "visual_query": {"type": "string"}
                    },
                    "required": ["narration", "caption", "visual_query"]
                }
            }
        },
        "required": [
            "total_parts", "series_title", "series_plan",
            "part_title", "part_summary", "description", "tags", "scenes"
        ]
    }

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": max_tokens,
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
            "thinkingConfig": {"thinkingLevel": thinking_level}
        },
    }

    for model_name in models:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={GEMINI_KEY}"
        )
        print(f"\n=== Trying model: {model_name} ===")
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.post(url, json=payload, timeout=90)
                if r.status_code == 200:
                    text = extract_text_from_gemini_response(r.json())
                    data = parse_json_script(text)
                    print(f"Success with {model_name} (attempt {attempt})")
                    return data
                elif r.status_code in (429, 500, 502, 503, 504):
                    wait = (2 ** attempt) + random.uniform(0.5, 1.5)
                    print(f"{model_name} busy ({r.status_code}), waiting {wait:.1f}s...")
                    time.sleep(wait)
                elif r.status_code == 404:
                    print(f"{model_name} not available (404).")
                    break
                else:
                    print(f"{model_name} error {r.status_code}: {r.text[:200]}")
                    break
            except Exception as e:
                wait = 2 ** attempt
                print(f"{model_name} exception: {e}. Waiting {wait}s...")
                time.sleep(wait)

    raise RuntimeError("All Gemini models failed.")


async def _edge_tts_try(text, out_mp3):
    comm = edge_tts.Communicate(
        text,
        CONFIG["tts_voice"],
        rate=CONFIG["tts_rate"],
    )
    await comm.save(out_mp3)


async def tts_scene(text, out_mp3):
    # 1) Google Cloud TTS (if credentials secret is provided)
    if texttospeech is not None and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        try:
            client = texttospeech.TextToSpeechClient()
            synthesis_input = texttospeech.SynthesisInput(text=text)
            voice_name = CONFIG.get("google_tts_voice", "hi-IN-Wavenet-B")
            voice = texttospeech.VoiceSelectionParams(
                language_code="hi-IN",
                name=voice_name,
                ssml_gender=texttospeech.SsmlVoiceGender.MALE
            )
            rate_str = CONFIG.get("tts_rate", "+5%").replace("%", "")
            speaking_rate = 1.0 + (float(rate_str) / 100.0)
            audio_config = texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.MP3,
                speaking_rate=speaking_rate,
                pitch=0.0
            )
            response = client.synthesize_speech(
                input=synthesis_input, voice=voice, audio_config=audio_config
            )
            with open(out_mp3, "wb") as out:
                out.write(response.audio_content)
            if os.path.getsize(out_mp3) > 1000:
                print(f"TTS ok via Google Cloud TTS: {voice_name}")
                return
        except Exception as e:
            print(f"Google Cloud TTS failed: {e}")

    # 2) Edge-TTS with limited retries
    last_err = None
    for attempt in range(1, 3):
        try:
            await _edge_tts_try(text, out_mp3)
            if os.path.getsize(out_mp3) > 1000:
                print(f"TTS ok via Edge-TTS (attempt {attempt})")
                return
        except Exception as e:
            last_err = e
            wait = 2 ** attempt
            print(f"Edge-TTS fail attempt {attempt}: {e}. Waiting {wait}s...")
            await asyncio.sleep(wait)

    # 3) gTTS fallback with multiple TLDs
    if gTTS is not None:
        for tld in ["co.in", "com", "com.au", "co.uk", "ca", "ie"]:
            for sub_attempt in range(1, 3):
                try:
                    tts = gTTS(text=text, lang="hi", tld=tld, slow=False)
                    tts.save(out_mp3)
                    if os.path.getsize(out_mp3) > 1000:
                        print(f"TTS ok via gTTS fallback (tld={tld}, attempt={sub_attempt})")
                        return
                except Exception as e:
                    print(f"gTTS fail tld={tld} attempt={sub_attempt}: {e}")
                    time.sleep(2)

    raise RuntimeError(f"All TTS engines failed. Last Edge error: {last_err}")


def audio_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path
    ]).decode().strip()
    return float(out)


def get_english_font(size):
    patterns = [
        "/usr/share/fonts/**/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/**/LiberationSans-Bold.ttf",
        "/usr/share/fonts/**/NotoSans-Bold.ttf",
    ]
    for p in patterns:
        found = glob.glob(p, recursive=True)
        if found:
            try:
                return ImageFont.truetype(found[0], size)
            except Exception:
                pass
    return ImageFont.load_default()


def is_image_url(url):
    u = url.lower()
    return any(x in u for x in [
        ".jpg", ".jpeg", ".png", ".webp", ".gif", ".svg",
        "imagedelivery.net", "/thumbnail", "/poster", "/thumb"
    ])


def probe_video_url(url):
    """Check if URL is a valid MP4 or HLS manifest."""
    try:
        if url.lower().endswith(".m3u8"):
            r = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=20,
                stream=True
            )
            if r.status_code == 200:
                txt = r.raw.read(100, decode_content=True).decode("utf-8", errors="ignore")
                if "#EXTM3U" in txt:
                    return "hls"
            return None

        r = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=20,
            stream=True
        )
        print(f"Probe {url[:90]} -> status={r.status_code} ctype={r.headers.get('Content-Type')}")
        if r.status_code != 200:
            return None
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "video" in ctype or "octet-stream" in ctype:
            return "mp4"
        # Check MP4 signature in first bytes
        chunk = r.raw.read(64, decode_content=True)
        if b"ftyp" in chunk or b"moov" in chunk:
            return "mp4"
        if b"#EXTM3U" in chunk:
            return "hls"
    except Exception as e:
        print("Probe error:", e)
    return None


def download_media_to_mp4(url, out_path, kind="mp4", min_bytes=40000):
    try:
        if kind == "hls":
            print(f"Downloading HLS via ffmpeg: {url[:90]}")
            res = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", url,
                    "-c", "copy",
                    "-bsf:a", "aac_adtstoasc",
                    out_path
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=120
            )
            if res.returncode != 0:
                # Retry with re-encode if copy failed
                res = subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", url,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                        "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k",
                        out_path
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=120
                )
            if res.returncode != 0:
                print("HLS download failed:", res.stderr[-500:])
                return False
        else:
            r = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                timeout=90,
                stream=True
            )
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(1024 * 64):
                    if chunk:
                        f.write(chunk)
        size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
        print(f"Saved {out_path}: {size} bytes")
        return size > min_bytes
    except Exception as e:
        print("Download media failed:", e)
        return False


def extract_hits_from_json(js):
    if isinstance(js, list):
        return js
    if isinstance(js, dict):
        for key in ("hits", "videos", "results", "data", "items"):
            val = js.get(key)
            if isinstance(val, list):
                return val
    return []


def get_coverr_headers_options():
    return [
        {"Authorization": f"Bearer {COVERR_KEY}", "User-Agent": "Mozilla/5.0"},
        {"x-api-key": COVERR_KEY, "User-Agent": "Mozilla/5.0"},
        {"Authorization": COVERR_KEY, "User-Agent": "Mozilla/5.0"},
    ]


def request_coverr(query=None, page_size=20):
    if not COVERR_KEY:
        raise RuntimeError("COVERR_API_KEY missing in GitHub Secrets!")

    q_label = query if query else "FEED"
    for headers in get_coverr_headers_options():
        params = {"page_size": page_size, "v": "3.6"}
        if query:
            params["query"] = query
        try:
            r = requests.get("https://api.coverr.co/videos", headers=headers, params=params, timeout=30)
            print(f"Coverr search query='{q_label}' status={r.status_code}")
            if r.status_code == 200:
                hits = extract_hits_from_json(r.json())
                print(f"Coverr hits: {len(hits)}")
                if hits:
                    return hits
            elif r.status_code == 429:
                print("Coverr rate limit 429, waiting 5s...")
                time.sleep(5)
            elif r.status_code in (401, 403):
                print(f"Coverr auth issue {r.status_code}: {r.text[:200]}")
        except Exception as e:
            print("Coverr search exception:", e)
    return []


def find_video_url_in_obj(obj):
    """Recursively search for valid video URLs (mp4/m3u8) in API JSON."""
    if isinstance(obj, dict):
        # check known keys first
        for k in ("mp4_download", "mp4", "mp4_preview", "hd", "sd", "max", "video", "url", "download_url"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip().lower().startswith("http"):
                u = v.strip()
                if not is_image_url(u) and (".mp4" in u.lower() or ".m3u8" in u.lower() or "videodelivery.net" in u.lower()):
                    return u
        for k, v in obj.items():
            if k in ("poster", "thumbnail", "thumb", "image", "cover"):
                continue
            res = find_video_url_in_obj(v)
            if res:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = find_video_url_in_obj(item)
            if res:
                return res
    elif isinstance(obj, str):
        u = obj.strip()
        if u.lower().startswith("http") and not is_image_url(u):
            if ".mp4" in u.lower() or ".m3u8" in u.lower() or "videodelivery.net" in u.lower():
                return u
    return None


def fetch_coverr_video_detail(video_id):
    if not video_id:
        return None
    endpoints = [
        f"https://api.coverr.co/videos/{video_id}",
        f"https://api.coverr.co/v3/videos/{video_id}",
    ]
    for headers in get_coverr_headers_options():
        for url in endpoints:
            try:
                r = requests.get(url, headers=headers, params={"v": "3.6"}, timeout=20)
                if r.status_code == 200:
                    js = r.json()
                    found = find_video_url_in_obj(js)
                    if found:
                        print(f"Coverr detail API returned video URL: {found[:100]}")
                        return found
            except Exception as e:
                print("Coverr detail fetch error:", e)
    return None


def resolve_coverr_hit(hit):
    """Return (url, kind) where kind is 'mp4' or 'hls' for a Coverr hit."""
    if not isinstance(hit, dict):
        return None, None

    hit_id = hit.get("video_id") or hit.get("id")
    base = hit.get("base_filename")
    pb = hit.get("playback_id")

    # 1) Direct video URL inside hit (if any)
    direct = find_video_url_in_obj(hit)
    if direct:
        kind = probe_video_url(direct)
        if kind:
            return direct, kind

    # 2) Coverr single-video detail API
    detail_url = fetch_coverr_video_detail(hit_id)
    if detail_url:
        kind = probe_video_url(detail_url)
        if kind:
            return detail_url, kind

    # 3) Coverr CDN patterns from base_filename
    if base:
        cdn_candidates = [
            f"https://cdn.coverr.co/videos/{base}/720p.mp4",
            f"https://cdn.coverr.co/videos/{base}/1080p.mp4",
            f"https://cdn.coverr.co/videos/{base}/360p.mp4",
            f"https://cdn.coverr.co/videos/{base}/720p",
            f"https://cdn.coverr.co/videos/{base}/1080p",
            f"https://cdn.coverr.co/videos/{base}/original.mp4",
            f"https://cdn.coverr.co/videos/{base}/{base}.mp4",
        ]
        for c in cdn_candidates:
            kind = probe_video_url(c)
            if kind:
                return c, kind

    # 4) Cloudflare Stream from playback_id
    if pb:
        cf_candidates = [
            (f"https://videodelivery.net/{pb}/downloads/default.mp4", "mp4"),
            (f"https://videodelivery.net/{pb}/manifest/video.m3u8", "hls"),
        ]
        for url, expected_kind in cf_candidates:
            kind = probe_video_url(url)
            if kind:
                return url, kind

    return None, None


def coverr_hit_description(hit):
    """Collect searchable descriptive fields from a Coverr result."""
    fields = {
        "title", "name", "description", "tags", "keywords", "category",
        "categories", "slug", "alt", "caption"
    }
    found = []

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key.lower() in fields:
                    if isinstance(child, str):
                        found.append(child)
                    elif isinstance(child, list):
                        found.extend(str(x) for x in child if isinstance(x, (str, int, float)))
                if isinstance(child, (dict, list)):
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(hit)
    return " ".join(found).lower()


def coverr_search_queries(visual_query, caption):
    """Prefer scene-specific Coverr searches and avoid a generic feed fallback."""
    stop = {
        "and", "the", "for", "with", "from", "into", "cost", "costs",
        "investment", "breakdown", "watch", "next", "part", "commercial",
        "insight", "insights", "guide", "video"
    }
    queries = []
    caption_words = re.findall(r"[a-zA-Z]{3,}", (caption or "").lower())
    specific = [w for w in caption_words if w not in stop]
    if specific:
        queries.append(" ".join(specific[:3]))
        if len(specific) > 1:
            queries.append(" ".join(specific[:2]))
    visual = re.sub(r"[^a-zA-Z0-9\s]", " ", visual_query or "").strip().lower()
    if visual:
        queries.append(visual)
    return list(dict.fromkeys(q for q in queries if q))


def coverr_hit_matches_scene(hit, caption, visual_query):
    """Reject known error-page footage and require scene words in clip metadata."""
    description = coverr_hit_description(hit)
    if not description:
        print("Skipping Coverr hit with no descriptive metadata; relevance cannot be checked.")
        return False

    bad_markers = (
        "404", "page not found", "not found page", "error page", "website error",
        "sneaker", "sneakers", "footwear", "shoes"
    )
    if any(marker in description for marker in bad_markers):
        print(f"Skipping irrelevant Coverr hit: {description[:160]}")
        return False

    stop = {
        "and", "the", "for", "with", "from", "into", "cost", "costs",
        "investment", "breakdown", "watch", "next", "part", "commercial",
        "insight", "insights", "guide", "video"
    }
    concrete = [
        w for w in re.findall(r"[a-zA-Z]{3,}", (caption or "").lower())
        if w not in stop
    ]
    query_words = re.findall(r"[a-zA-Z]{3,}", (visual_query or "").lower())
    generic = {"office", "construction", "building", "interior", "architecture", "fitout"}
    concrete = [w for w in concrete if w not in generic]
    if not concrete:
        concrete = query_words
    synonyms = {
        "partition": {"partition", "drywall", "wall", "walls"},
        "walls": {"partition", "drywall", "wall", "walls"},
        "flooring": {"floor", "flooring", "tile", "tiles", "wooden"},
        "tiles": {"floor", "flooring", "tile", "tiles", "wooden"},
        "electrical": {"electrical", "electricity", "wiring", "cable", "lighting"},
        "hvac": {"hvac", "ventilation", "air conditioning", "air conditioner"},
    }
    terms = set()
    for word in concrete:
        terms.update(synonyms.get(word, {word}))
    matched = [term for term in terms if term in description]
    if not matched:
        print(
            "Skipping Coverr hit without a scene-topic match: "
            f"caption='{caption}' description='{description[:160]}'"
        )
        return False
    return True


def validate_downloaded_video(path):
    """Use ffprobe to ensure the downloaded candidate is an actual video file."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,width,height",
                "-show_entries", "format=duration", "-of", "json", path
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20
        )
        if result.returncode != 0:
            print("Downloaded candidate failed ffprobe validation.")
            return False
        info = json.loads(result.stdout or "{}")
        streams = info.get("streams") or []
        duration = float((info.get("format") or {}).get("duration") or 0)
        if not streams or duration < 1:
            print("Downloaded candidate has no usable video stream or is too short.")
            return False
        return True
    except Exception as e:
        print("Downloaded candidate validation failed:", e)
        return False


def fetch_and_download_coverr_clip(query, clip_path, caption=""):
    search_queries = coverr_search_queries(query, caption)
    seen_ids = set()

    for sq in search_queries:
        hits = request_coverr(query=sq, page_size=30)
        if not hits:
            continue

        for hit in hits:
            if not isinstance(hit, dict):
                continue
            uid = hit.get("video_id") or hit.get("id") or hit.get("base_filename")
            if not uid or uid in seen_ids:
                continue
            seen_ids.add(uid)

            if not coverr_hit_matches_scene(hit, caption, query):
                continue
            if uid in USED_COVERR_KEYS:
                continue

            url, kind = resolve_coverr_hit(hit)
            if not url:
                continue

            print(f"Resolved Coverr clip ({kind}) for '{sq}': {url[:110]}")
            if not download_media_to_mp4(url, clip_path, kind=kind, min_bytes=40000):
                continue
            if not validate_downloaded_video(clip_path):
                try:
                    os.remove(clip_path)
                except OSError:
                    pass
                continue

            USED_COVERR_KEYS.add(uid)
            title = coverr_hit_description(hit)
            print(f"Coverr clip accepted: query='{sq}' title='{title[:120]}'")
            return {
                "query": sq,
                "video_id": str(uid),
                "title": title[:300],
                "url": url,
                "kind": kind,
            }

    raise RuntimeError(
        f"No relevant, playable Coverr clip found for caption='{caption}' "
        f"visual_query='{query}'. Tried: {search_queries}. "
        "No unrelated feed clip was used."
    )


def seconds_to_ass_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def write_ass_file(scenes, work_dir, out_ass, series_title, part_no, total_parts):
    font_size = 58
    margin_v = 260
    max_chars = 24

    lines = [
        "[Script Info]",
        "Title: Blueprint BOT English Captions",
        "ScriptType: v4.00+",
        f"PlayResX: {WIDTH}",
        f"PlayResY: {HEIGHT}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,DejaVu Sans,{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,{margin_v},1",
        "Style: Header,DejaVu Sans,40,&H0000FFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2,0,8,40,40,110,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    ]

    current = 0.0
    for idx, scene in enumerate(scenes):
        audio_path = os.path.join(work_dir, f"audio_{idx}.mp3")
        dur = max(audio_duration(audio_path), 2.0)
        start = seconds_to_ass_time(current)
        end = seconds_to_ass_time(current + dur)

        caption_text = sanitize_english_caption(
            scene.get("caption", ""),
            scene.get("visual_query", "Fitout Insight")
        )
        wrapped_lines = textwrap.wrap(caption_text, width=max_chars)[:3]
        ass_text = "\\N".join(wrapped_lines)

        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{ass_text}")
        current += dur

    header_text = f"PART {part_no}/{total_parts} • {series_title[:38]}"
    lines.append(
        f"Dialogue: 1,{seconds_to_ass_time(0)},{seconds_to_ass_time(current)},Header,,0,0,0,,{header_text}"
    )

    with open(out_ass, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("English ASS captions written:", out_ass)


def render_scene(idx, scene, work_dir):
    audio_path = os.path.join(work_dir, f"audio_{idx}.mp3")
    asyncio.run(tts_scene(scene["narration"], audio_path))
    dur = max(audio_duration(audio_path), 2.0)

    clip_path = os.path.join(work_dir, f"clip_{idx}.mp4")
    scene["coverr_source"] = fetch_and_download_coverr_clip(
        scene.get("visual_query", "office"),
        clip_path,
        scene.get("caption", "")
    )

    out_scene = os.path.join(work_dir, f"scene_{idx}.mp4")

    scale_crop = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},fps={TARGET_FPS},"
        f"eq=brightness=-0.05:saturation=1.0"
    )

    cmd = [
        "ffmpeg", "-y",
        "-stream_loop", "-1", "-i", clip_path,
        "-i", audio_path,
        "-filter_complex", f"[0:v]{scale_crop}[v]",
        "-map", "[v]", "-map", "1:a",
        "-t", f"{dur:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
        "-shortest", out_scene
    ]
    run_ffmpeg(cmd)
    return out_scene


def concat_and_burn_subtitles(scene_files, scenes, out_file, work_dir, series_title, part_no, total_parts):
    list_file = os.path.join(work_dir, "concat.txt")
    with open(list_file, "w") as f:
        for sf in scene_files:
            f.write(f"file '{os.path.abspath(sf)}'\n")

    ass_file = os.path.join(work_dir, "captions.ass")
    write_ass_file(scenes, work_dir, ass_file, series_title, part_no, total_parts)

    run_ffmpeg([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", list_file,
        "-vf", f"ass={ass_file}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart",
        out_file
    ])
    print("Subtitled universal MP4 ready:", out_file)


def make_thumbnail(text, out_jpg, top_label="BLUEPRINT BOT"):
    w, h = (1280, 720)
    img = Image.new("RGB", (w, h), (10, 20, 35))
    draw = ImageDraw.Draw(img)

    title_text = sanitize_english_caption(text, "COMMERCIAL FITOUT INSIGHTS").upper()
    font = get_english_font(72)
    lines = textwrap.wrap(title_text, width=20)[:3]
    y = 190
    for line in lines:
        draw.text((70, y), line, font=font, fill=(255, 255, 255))
        y += 100

    small = get_english_font(36)
    draw.text((70, 620), top_label, font=small, fill=(120, 190, 255))
    img.save(out_jpg, quality=90)


def upload_youtube(video_path, title, description, tags, thumbnail_path, is_short=False):
    creds = Credentials(
        token=None,
        refresh_token=REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        scopes=["https://www.googleapis.com/auth/youtube.upload"]
    )
    youtube = build("youtube", "v3", credentials=creds)

    title = title.strip()
    if is_short:
        if "#shorts" not in title.lower():
            title = f"{title[:80]} #Shorts"
        if "#Shorts" not in description:
            description += "\n#Shorts"

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:4900],
            "tags": tags[:15],
            "categoryId": "27"
        },
        "status": {
            "privacyStatus": CONFIG.get("privacy_status", "public"),
            "selfDeclaredMadeForKids": False
        }
    }

    media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"Upload progress: {int(status.progress() * 100)}%")

    video_id = response["id"]
    print("Uploaded YouTube video ID:", video_id)

    if thumbnail_path and os.path.exists(thumbnail_path):
        try:
            youtube.thumbnails().set(
                videoId=video_id,
                media_body=MediaFileUpload(thumbnail_path)
            ).execute()
            print("Thumbnail set.")
        except Exception as e:
            print("Thumbnail warning:", e)

    return video_id


def compile_long_video(parts, out_long_path):
    list_file = os.path.join("work", "long_concat.txt")
    with open(list_file, "w") as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p['file'])}'\n")

    temp_vertical = os.path.join("work", "temp_vertical_long.mp4")
    run_ffmpeg([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_file, "-c", "copy", temp_vertical
    ])

    filter_complex = (
        "[0:v]split=2[bg][fg];"
        "[bg]scale=1920:1080:force_original_aspect_ratio=increase,"
        "crop=1920:1080,boxblur=25:5[bg2];"
        "[fg]scale=-1:1080[fg2];"
        "[bg2][fg2]overlay=(W-w)/2:(H-h)/2[v]"
    )
    run_ffmpeg([
        "ffmpeg", "-y",
        "-i", temp_vertical,
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "0:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart",
        out_long_path
    ])
    print("Long compilation ready:", out_long_path)


def normalize_plan(plan, total_parts):
    plan = [str(x).strip() for x in (plan or []) if str(x).strip()]
    plan = plan[:total_parts]
    while len(plan) < total_parts:
        plan.append(f"Part {len(plan)+1} continuation with practical fitout details")
    return plan


def main():
    os.makedirs("work", exist_ok=True)
    os.makedirs(SERIES_DIR, exist_ok=True)

    state = load_state()

    if RESET_SERIES:
        print("RESET_SERIES=true -> clearing active series.")
        state["active_series"] = None
        clean_series_files()

    active = state.get("active_series")
    if active is None:
        topic = pick_topic()
        min_parts = int(CONFIG.get("min_series_parts", 3))
        max_parts = int(CONFIG.get("max_series_parts", 8))
        forced_parts = TOTAL_PARTS_INPUT if TOTAL_PARTS_INPUT > 0 else 0

        print(f"Starting NEW series | topic={topic} | forced_parts={forced_parts} | min={min_parts} max={max_parts}")
        prompt = build_series_plan_prompt(topic, min_parts, max_parts, forced_parts)
        data = call_gemini_prompt(prompt)

        plan = data.get("series_plan") or []
        if forced_parts > 0:
            total_parts = forced_parts
        else:
            ai_parts = int(data.get("total_parts") or len(plan) or min_parts)
            total_parts = max(min_parts, min(max_parts, ai_parts))

        plan = normalize_plan(plan, total_parts)
        part_no = 1

        active = {
            "topic": topic,
            "series_title": data["series_title"],
            "total_parts": total_parts,
            "current_part": 1,
            "plan": plan,
            "parts": []
        }
        state["active_series"] = active
    else:
        part_no = int(active["current_part"])
        total_parts = int(active["total_parts"])
        topic = active["topic"]
        print(f"Continuing series | topic={topic} | part={part_no}/{total_parts}")

        prompt = build_next_part_prompt(
            topic,
            active["series_title"],
            active["plan"],
            active["parts"],
            part_no,
            total_parts
        )
        data = call_gemini_prompt(prompt)
        data["series_title"] = active["series_title"]
        data["series_plan"] = active["plan"]

    with open("work/meta.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    scene_files = []
    for i, scene in enumerate(data["scenes"]):
        print(f"Rendering scene {i + 1}/{len(data['scenes'])}...")
        sf = render_scene(i, scene, "work")
        scene_files.append(sf)
        with open("work/meta.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    short_out = os.path.join("work", "short_output.mp4")
    concat_and_burn_subtitles(
        scene_files,
        data["scenes"],
        short_out,
        "work",
        active["series_title"],
        part_no,
        total_parts
    )
    print("Part Short ready:", short_out, os.path.getsize(short_out), "bytes")

    part_file = os.path.join(SERIES_DIR, f"part_{part_no:02d}.mp4")
    shutil.copy(short_out, part_file)

    thumb_path = os.path.join("work", "thumbnail.jpg")
    make_thumbnail(
        f"PART {part_no}/{total_parts}: {data['part_title']}",
        thumb_path,
        top_label=f"BLUEPRINT BOT • SERIES PART {part_no}/{total_parts}"
    )

    uploaded_id = None
    if not DRY_RUN:
        short_title = f"Part {part_no}/{total_parts}: {data['part_title']}"
        short_desc = data.get("description", "")
        short_desc += f"\n\nSeries: {active['series_title']}"
        short_desc += "\n\nStock footage provided by Coverr."
        uploaded_id = upload_youtube(
            short_out,
            short_title,
            short_desc,
            data.get("tags", []),
            thumb_path,
            is_short=True
        )
    else:
        print("DRY_RUN=true -> skipping Short upload.")

    active["parts"].append({
        "part": part_no,
        "title": data["part_title"],
        "summary": data.get("part_summary", ""),
        "file": part_file,
        "video_id": uploaded_id
    })
    active["current_part"] = part_no + 1

    series_finished = active["current_part"] > total_parts
    if series_finished:
        print("🎉 Series complete! Compiling long-form video...")
        long_out = os.path.join("work", "long_compilation.mp4")
        compile_long_video(active["parts"], long_out)

        long_thumb = os.path.join("work", "long_thumbnail.jpg")
        make_thumbnail(
            active["series_title"],
            long_thumb,
            top_label="BLUEPRINT BOT • FULL GUIDE"
        )

        if not DRY_RUN:
            parts_list = "\n".join(
                f"Part {p['part']}: {p['title']}" for p in active["parts"]
            )
            long_title = f"{active['series_title']} — Complete Guide"
            long_desc = (
                f"Full compilation of our {total_parts}-part series on: {active['topic']}\n\n"
                f"{parts_list}\n\n"
                "Stock footage provided by Coverr.\n"
                "#CommercialFitout #Construction #BlueprintBOT"
            )
            upload_youtube(
                long_out,
                long_title,
                long_desc,
                ["commercial fitout", "construction", "office interior", "MEP", "BOQ"],
                long_thumb,
                is_short=False
            )
        else:
            print("DRY_RUN=true -> skipping Long video upload.")

        state["active_series"] = None
        clean_series_files()
    else:
        state["active_series"] = active

    save_state(state)
    print("State saved. Series finished:", series_finished)


if __name__ == "__main__":
    main()
