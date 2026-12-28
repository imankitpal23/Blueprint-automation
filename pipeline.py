import asyncio
import glob
import json
import os
import random
import re
import subprocess
import textwrap
import time
import urllib.parse

import edge_tts
import requests
from PIL import Image, ImageDraw, ImageFont
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

CONFIG = json.load(open("config.json", encoding="utf-8"))

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
COVERR_KEY = os.environ.get("COVERR_API_KEY", "")
CLIENT_ID = os.environ["YOUTUBE_CLIENT_ID"]
CLIENT_SECRET = os.environ["YOUTUBE_CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["YOUTUBE_REFRESH_TOKEN"]

FORMAT = os.environ.get("FORMAT", "short").lower()
DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"
TOPIC = os.environ.get("TOPIC", "").strip()

WIDTH, HEIGHT = (1080, 1920) if FORMAT == "short" else (1920, 1080)
TARGET_FPS = 30


def run_ffmpeg(cmd):
    print("CMD:", " ".join(cmd))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print("FFMPEG ERROR:\n", res.stderr[-2000:])
        raise RuntimeError("FFmpeg command failed")
    return res


def pick_topic():
    if TOPIC and TOPIC.lower() not in ("none", "null"):
        return TOPIC
    return random.choice(CONFIG["default_topics"])


def build_prompt(topic):
    if FORMAT == "short":
        structure = (
            "Create a YouTube Short script of 35-50 seconds total.\n"
            "4 to 5 scenes only. Each scene narration must be 1-2 short sentences (15-25 words) for fast pacing.\n"
            "Scene 1 must be a strong 3-second hook.\n"
            "Middle scenes give 2-3 sharp practical insights.\n"
            "Last scene must give a cliffhanger/CTA pointing to the detailed long video."
        )
    else:
        structure = (
            "Create a detailed YouTube long-form video script of 5 to 7 minutes total.\n"
            "10 to 14 scenes. Each scene narration must be 3-5 sentences (45-70 words).\n"
            "Include practical cost breakdown, timeline, compliance points and 3 mistakes/cost-saving tips.\n"
            "End with a clear summary and CTA."
        )

    return f"""
You are a YouTube scriptwriter for a channel called "{CONFIG['channel_name']}".
Niche: {CONFIG['niche']}.

Topic: {topic}

{structure}

STRICT LANGUAGE RULES:
1. "narration": Natural spoken Hinglish (Hindi in Devanagari script + English technical words). This is ONLY for voiceover.
2. "caption": MUST be 100% PURE ENGLISH ONLY. 4 to 8 words. NO Hindi, NO Devanagari, NO Roman Hindi/Hinglish words (DO NOT use words like kaise, karein, mein, aur, ke, ki, ka, ko, se, hai, hone, wale, kyun, kya, etc.).
   Good examples: "3 costly office fitout mistakes", "Check fire NOC compliance first", "False ceiling vs MEP conflict".
3. "thumbnail_text": MUST be 100% PURE ENGLISH ONLY, 2-5 words, uppercase friendly.
4. "title": Catchy Hinglish/English title (max 90 chars).
5. "visual_query": short English stock search query (2-4 words) describing a concrete scene (e.g., "modern office ceiling", "glass partition construction", "HVAC duct installation").

Return ONLY valid JSON in this exact format:
{{
  "title": "Catchy title",
  "thumbnail_text": "PURE ENGLISH THUMBNAIL TEXT",
  "description": "SEO description with hashtags and credit 'Visuals provided by Coverr / Free image APIs'",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "scenes": [
    {{
      "narration": "Spoken Hinglish line in Devanagari Hindi + English technical words",
      "caption": "PURE ENGLISH subtitle text (4-8 words, no Hindi/Hinglish)",
      "visual_query": "short English visual search query (2-4 words)"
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


def sanitize_english_caption(caption, fallback_query="Commercial Fitout Insight"):
    """Ensure caption has no Devanagari/Hindi; fallback to clean English."""
    if not caption:
        return fallback_query.title()
    # Agar Devanagari mila toh hata do
    cleaned = re.sub(r"[\u0900-\u097F]+", "", caption).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Common Roman Hindi words check (basic safeguard)
    roman_hindi = r"\b(kaise|karein|mein|aur|ke|ki|ka|ko|se|hai|hone|wale|kyun|kya|kaunsa|kaunse|liye|karna|karte|hota|hoti|hain)\b"
    if re.search(roman_hindi, cleaned, re.I) or len(cleaned) < 3:
        return fallback_query.title()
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
    data["thumbnail_text"] = sanitize_english_caption(
        data.get("thumbnail_text", ""),
        "FITOUT INSIGHTS"
    ).upper()
    return data


def get_model_list():
    models = [CONFIG["gemini_model"]] + CONFIG.get("gemini_models", [])
    return list(dict.fromkeys(models))


def call_gemini(topic):
    prompt = build_prompt(topic)
    models = get_model_list()
    max_retries = int(CONFIG.get("max_retries_per_model", 3))
    max_tokens = int(CONFIG.get("max_output_tokens", 8192))
    thinking_level = CONFIG.get("thinking_level", "MINIMAL")

    response_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "thumbnail_text": {"type": "string"},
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
        "required": ["title", "thumbnail_text", "description", "tags", "scenes"]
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


async def tts_scene(text, out_mp3):
    last_err = None
    for attempt in range(1, 6):
        try:
            comm = edge_tts.Communicate(
                text,
                CONFIG["tts_voice"],
                rate=CONFIG["tts_rate"],
            )
            await comm.save(out_mp3)
            if os.path.getsize(out_mp3) > 1000:
                print(f"TTS ok (attempt {attempt})")
                return
        except Exception as e:
            last_err = e
            wait = 2 ** attempt
            print(f"TTS fail attempt {attempt}: {e}. Waiting {wait}s...")
            await asyncio.sleep(wait)
    raise RuntimeError(f"TTS failed after retries: {last_err}")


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


def download_file(url, out_path, min_bytes=10000):
    try:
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
        return os.path.getsize(out_path) > min_bytes
    except Exception as e:
        print("Download failed:", e)
        return False


def extract_coverr_url(hit):
    urls = hit.get("urls") or {}
    if isinstance(urls, dict):
        for k in ("mp4_download", "mp4", "mp4_preview", "video"):
            if urls.get(k):
                return urls[k]
    for k in ("download_url", "video_url", "url"):
        if hit.get(k):
            return hit[k]
    return None


def fetch_coverr_video(query):
    if not COVERR_KEY:
        return None
    queries = [query] + CONFIG.get("coverr_fallback_queries", [])
    headers_list = [
        {"Authorization": f"Bearer {COVERR_KEY}", "User-Agent": "Mozilla/5.0"},
        {"x-api-key": COVERR_KEY, "User-Agent": "Mozilla/5.0"},
    ]
    for q in queries:
        for headers in headers_list:
            try:
                r = requests.get(
                    "https://api.coverr.co/videos",
                    headers=headers,
                    params={"query": q, "page_size": 10},
                    timeout=30
                )
                if r.status_code == 200:
                    hits = r.json().get("hits", [])
                    random.shuffle(hits)
                    if FORMAT == "short":
                        ordered = [h for h in hits if h.get("is_vertical")] + hits
                    else:
                        ordered = [h for h in hits if not h.get("is_vertical")] + hits
                    for hit in ordered:
                        link = extract_coverr_url(hit)
                        if link:
                            print(f"Coverr clip found for '{q}'")
                            return link
                elif r.status_code == 429:
                    time.sleep(5)
            except Exception as e:
                print("Coverr error:", e)
    return None


def fetch_pollinations_image(query, out_path):
    prompt = (
        f"{query}, modern commercial construction and commercial office fitout, "
        "photorealistic architectural interior, cinematic lighting, high detail, 8k"
    )
    encoded = urllib.parse.quote(prompt)
    for attempt in range(1, 3):
        seed = random.randint(1, 999999)
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={WIDTH}&height={HEIGHT}&nologo=true&seed={seed}&model=flux"
        )
        try:
            if download_file(url, out_path, min_bytes=15000):
                print("Pollinations image OK")
                return True
        except Exception as e:
            print("Pollinations error:", e)
        time.sleep(2)
    return False


def fetch_openverse_image(query, out_path):
    try:
        r = requests.get(
            "https://api.openverse.org/v1/images/",
            params={"q": query, "page_size": 5, "mature": "false"},
            headers={"User-Agent": "BlueprintBot/1.0"},
            timeout=30
        )
        if r.status_code == 200:
            results = r.json().get("results", [])
            random.shuffle(results)
            for item in results:
                img_url = item.get("url")
                if img_url and download_file(img_url, out_path, min_bytes=12000):
                    print("Openverse image OK")
                    return True
    except Exception as e:
        print("Openverse error:", e)
    return False


def fetch_wikimedia_image(query, out_path):
    try:
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": 5,
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": WIDTH,
            "format": "json"
        }
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params=params,
            headers={"User-Agent": "BlueprintBot/1.0"},
            timeout=30
        )
        if r.status_code == 200:
            pages = r.json().get("query", {}).get("pages", {})
            items = list(pages.values())
            random.shuffle(items)
            for page in items:
                infos = page.get("imageinfo", [])
                if not infos:
                    continue
                if not infos[0].get("mime", "").startswith("image/"):
                    continue
                img_url = infos[0].get("thumburl") or infos[0].get("url")
                if img_url and download_file(img_url, out_path, min_bytes=12000):
                    print("Wikimedia image OK")
                    return True
    except Exception as e:
        print("Wikimedia error:", e)
    return False


def fetch_picsum_image(out_path):
    try:
        seed = random.randint(1, 999999)
        url = f"https://picsum.photos/{WIDTH}/{HEIGHT}?random={seed}"
        if download_file(url, out_path, min_bytes=12000):
            print("Picsum image OK")
            return True
    except Exception as e:
        print("Picsum error:", e)
    return False


def make_clean_fallback_bg(out_png):
    img = Image.new("RGB", (WIDTH, HEIGHT), (12, 22, 38))
    draw = ImageDraw.Draw(img)
    step = 90
    for x in range(0, WIDTH, step):
        draw.line([(x, 0), (x, HEIGHT)], fill=(24, 44, 70), width=1)
    for y in range(0, HEIGHT, step):
        draw.line([(0, y), (WIDTH, y)], fill=(24, 44, 70), width=1)
    font = get_english_font(44)
    draw.text((70, HEIGHT - 160), "BLUEPRINT BOT", font=font, fill=(120, 190, 255))
    img.save(out_png)


def fetch_visual(scene, idx, work_dir):
    query = (scene.get("visual_query") or "construction site").strip()
    clip_path = os.path.join(work_dir, f"clip_{idx}.mp4")

    video_url = fetch_coverr_video(query)
    if video_url and download_file(video_url, clip_path, min_bytes=50000):
        return "video", clip_path

    image_path = os.path.join(work_dir, f"image_{idx}.jpg")
    if fetch_pollinations_image(query, image_path):
        return "image", image_path
    if fetch_openverse_image(query, image_path):
        return "image", image_path
    if fetch_wikimedia_image(query, image_path):
        return "image", image_path
    if fetch_picsum_image(image_path):
        return "image", image_path

    fallback_png = os.path.join(work_dir, f"fallback_{idx}.png")
    make_clean_fallback_bg(fallback_png)
    return "image", fallback_png


def seconds_to_ass_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def write_ass_file(scenes, work_dir, out_ass):
    font_size = 58 if FORMAT == "short" else 52
    margin_v = 260 if FORMAT == "short" else 120
    max_chars = 24 if FORMAT == "short" else 48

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

    with open(out_ass, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("English ASS captions written:", out_ass)


def render_scene(idx, scene, work_dir):
    audio_path = os.path.join(work_dir, f"audio_{idx}.mp3")
    asyncio.run(tts_scene(scene["narration"], audio_path))
    dur = max(audio_duration(audio_path), 2.0)

    visual_type, visual_path = fetch_visual(scene, idx, work_dir)
    out_scene = os.path.join(work_dir, f"scene_{idx}.mp4")

    scale_crop = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},fps={TARGET_FPS},"
        f"eq=brightness=-0.05:saturation=1.0"
    )

    if visual_type == "video":
        cmd = [
            "ffmpeg", "-y",
            "-stream_loop", "-1", "-i", visual_path,
            "-i", audio_path,
            "-filter_complex", f"[0:v]{scale_crop}[v]",
            "-map", "[v]", "-map", "1:a",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-shortest", out_scene
        ]
    else:
        frames = max(int(dur * TARGET_FPS), 30)
        zoom_filter = (
            f"scale={WIDTH*2}:{HEIGHT*2}:force_original_aspect_ratio=increase,"
            f"crop={WIDTH*2}:{HEIGHT*2},"
            f"zoompan=z='min(zoom+0.0008,1.18)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={frames}:s={WIDTH}x{HEIGHT}:fps={TARGET_FPS},"
            f"eq=brightness=-0.04:saturation=1.05"
        )
        cmd = [
            "ffmpeg", "-y",
            "-i", visual_path,
            "-i", audio_path,
            "-filter_complex", f"[0:v]{zoom_filter}[v]",
            "-map", "[v]", "-map", "1:a",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-shortest", out_scene
        ]

    run_ffmpeg(cmd)
    return out_scene


def concat_and_burn_subtitles(scene_files, scenes, out_file, work_dir):
    list_file = os.path.join(work_dir, "concat.txt")
    with open(list_file, "w") as f:
        for sf in scene_files:
            f.write(f"file '{os.path.abspath(sf)}'\n")

    ass_file = os.path.join(work_dir, "captions.ass")
    write_ass_file(scenes, work_dir, ass_file)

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


def make_thumbnail(meta, out_jpg):
    w, h = (1280, 720)
    img = Image.new("RGB", (w, h), (10, 20, 35))
    draw = ImageDraw.Draw(img)

    title_text = sanitize_english_caption(
        meta.get("thumbnail_text", ""),
        "COMMERCIAL FITOUT INSIGHTS"
    ).upper()
    font = get_english_font(72)
    lines = textwrap.wrap(title_text, width=20)[:3]
    y = 190
    for line in lines:
        draw.text((70, y), line, font=font, fill=(255, 255, 255))
        y += 100

    small = get_english_font(36)
    draw.text((70, 620), "BLUEPRINT BOT", font=small, fill=(120, 190, 255))
    img.save(out_jpg, quality=90)


def upload_youtube(video_path, meta, thumbnail_path=None):
    creds = Credentials(
        token=None,
        refresh_token=REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        scopes=["https://www.googleapis.com/auth/youtube.upload"]
    )
    youtube = build("youtube", "v3", credentials=creds)

    title = meta["title"]
    description = meta.get("description", "")
    if "coverr" not in description.lower():
        description += "\n\nVisuals: Coverr / Free image APIs."
    if FORMAT == "short":
        if "#shorts" not in title.lower():
            title = f"{title[:80]} #Shorts"
        description += "\n#Shorts"

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:4900],
            "tags": meta.get("tags", [])[:15],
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


def main():
    os.makedirs("work", exist_ok=True)
    topic = pick_topic()
    print(f"FORMAT={FORMAT} | DRY_RUN={DRY_RUN} | TOPIC={topic}")

    meta = call_gemini(topic)
    with open("work/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    scene_files = []
    for i, scene in enumerate(meta["scenes"]):
        print(f"Rendering scene {i + 1}/{len(meta['scenes'])}...")
        sf = render_scene(i, scene, "work")
        scene_files.append(sf)

    final_name = "short_output.mp4" if FORMAT == "short" else "long_output.mp4"
    final_path = os.path.join("work", final_name)
    concat_and_burn_subtitles(scene_files, meta["scenes"], final_path, "work")

    thumb_path = os.path.join("work", "thumbnail.jpg")
    make_thumbnail(meta, thumb_path)

    print("Final video ready:", final_path, os.path.getsize(final_path), "bytes")

    if DRY_RUN:
        print("DRY_RUN=true -> skipping YouTube upload. Download artifact to inspect.")
        return

    vid = upload_youtube(final_path, meta, thumb_path)
    print("DONE. Video ID:", vid)


if __name__ == "__main__":
    main()
