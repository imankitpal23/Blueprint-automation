import asyncio
import glob
import json
import os
import random
import re
import subprocess
import textwrap
import time

import edge_tts
import requests
from PIL import Image, ImageDraw, ImageFont
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

CONFIG = json.load(open("config.json", encoding="utf-8"))

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
COVERR_KEY = os.environ["COVERR_API_KEY"]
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
Language rule: {CONFIG['language']}.
Write natural spoken Hinglish, energetic and practical, suitable for Indian contractors, architects, business owners and fitout clients.
Avoid generic filler. Give specific numbers, checklists and practical examples (use realistic Indian market context).

Topic: {topic}

{structure}

Return ONLY valid JSON (no markdown fences) in this exact format:
{{
  "title": "Catchy Hinglish title (max 90 chars)",
  "description": "SEO description in Hinglish with hashtags and credit line 'Stock footage provided by Coverr'",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "scenes": [
    {{
      "narration": "Spoken Hinglish line in Devanagari Hindi + English technical words",
      "visual_query": "short English stock video search query (2-3 words)"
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
            "description": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "scenes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "narration": {"type": "string"},
                        "visual_query": {"type": "string"}
                    },
                    "required": ["narration", "visual_query"]
                }
            }
        },
        "required": ["title", "description", "tags", "scenes"]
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


def fetch_stock_video(query):
    queries = [query] + CONFIG.get("coverr_fallback_queries", [])
    headers_list = [
        {"Authorization": f"Bearer {COVERR_KEY}", "User-Agent": "Mozilla/5.0"},
        {"x-api-key": COVERR_KEY, "User-Agent": "Mozilla/5.0"},
    ]

    for q in queries:
        # 1) Coverr API try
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
                        preferred = [h for h in hits if h.get("is_vertical")]
                        ordered = preferred + hits
                    else:
                        preferred = [h for h in hits if not h.get("is_vertical")]
                        ordered = preferred + hits
                    for hit in ordered:
                        link = extract_coverr_url(hit)
                        if link:
                            print(f"Coverr clip found for '{q}'")
                            return link
                elif r.status_code in (401, 403):
                    continue
                elif r.status_code == 429:
                    print("Coverr rate limit, waiting 5s...")
                    time.sleep(5)
                else:
                    print(f"Coverr error {r.status_code}")
            except Exception as e:
                print("Coverr fetch failed:", e)

        # 2) Mixkit fallback (bina key)
        try:
            slug = q.replace(" ", "-")
            r = requests.get(
                f"https://mixkit.co/free-stock-video/{slug}/",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=30
            )
            if r.status_code == 200:
                links = re.findall(r'https://assets\.mixkit\.co/videos/[^"\']+\.mp4', r.text)
                if links:
                    print(f"Mixkit fallback clip found for '{q}'")
                    return random.choice(links)
        except Exception as e:
            print("Mixkit fallback failed:", e)

    return None


def download_file(url, out_path):
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60, stream=True)
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(1024 * 64):
                if chunk:
                    f.write(chunk)
        return os.path.getsize(out_path) > 10000
    except Exception as e:
        print("Download failed:", e)
        return False


def find_devanagari_font(size):
    patterns = [
        "/usr/share/fonts/**/NotoSansDevanagari*.ttf",
        "/usr/share/fonts/**/*Devanagari*.ttf",
        "/usr/share/fonts/**/*Lohit*Devanagari*.ttf",
        "/usr/share/fonts/**/NotoSans*.ttf",
        "/usr/share/fonts/**/DejaVuSans-Bold.ttf",
    ]
    for p in patterns:
        found = glob.glob(p, recursive=True)
        if found:
            try:
                return ImageFont.truetype(found[0], size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_fallback_bg(out_png, query):
    img = Image.new("RGB", (WIDTH, HEIGHT), (12, 22, 38))
    draw = ImageDraw.Draw(img)
    step = 90
    for x in range(0, WIDTH, step):
        draw.line([(x, 0), (x, HEIGHT)], fill=(24, 44, 70), width=1)
    for y in range(0, HEIGHT, step):
        draw.line([(0, y), (WIDTH, y)], fill=(24, 44, 70), width=1)
    font = find_devanagari_font(48)
    draw.text((70, HEIGHT // 2 - 40), f"Blueprint BOT\n{query}", font=font, fill=(140, 190, 255))
    img.save(out_png)


def seconds_to_ass_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def write_ass_file(scenes, work_dir, out_ass):
    font_size = 58 if FORMAT == "short" else 52
    margin_v = 260 if FORMAT == "short" else 120
    max_chars = 22 if FORMAT == "short" else 46

    lines = [
        "[Script Info]",
        "Title: Blueprint BOT Captions",
        "ScriptType: v4.00+",
        f"PlayResX: {WIDTH}",
        f"PlayResY: {HEIGHT}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,Noto Sans Devanagari,{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,{margin_v},1",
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

        text = scene["narration"].replace("\n", " ").strip()
        wrapped_lines = textwrap.wrap(text, width=max_chars)[:4]
        ass_text = "\\N".join(wrapped_lines)

        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{ass_text}")
        current += dur

    with open(out_ass, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("ASS captions written:", out_ass)


def render_scene(idx, scene, work_dir):
    audio_path = os.path.join(work_dir, f"audio_{idx}.mp3")
    asyncio.run(tts_scene(scene["narration"], audio_path))
    dur = max(audio_duration(audio_path), 2.0)

    clip_path = os.path.join(work_dir, f"clip_{idx}.mp4")
    video_url = fetch_stock_video(scene.get("visual_query", "construction"))
    has_clip = False
    if video_url:
        has_clip = download_file(video_url, clip_path)

    fallback_png = os.path.join(work_dir, f"fallback_{idx}.png")
    make_fallback_bg(fallback_png, scene.get("visual_query", "construction"))

    out_scene = os.path.join(work_dir, f"scene_{idx}.mp4")
    scale_crop = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},fps={TARGET_FPS},"
        f"eq=brightness=-0.06:saturation=0.9"
    )

    if has_clip:
        cmd = [
            "ffmpeg", "-y",
            "-stream_loop", "-1", "-i", clip_path,
            "-i", audio_path,
            "-filter_complex", f"[0:v]{scale_crop}[v]",
            "-map", "[v]", "-map", "1:a",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", out_scene
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-loop", "1", "-i", fallback_png,
            "-i", audio_path,
            "-filter_complex", f"[0:v]{scale_crop}[v]",
            "-map", "[v]", "-map", "1:a",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", out_scene
        ]

    run_ffmpeg(cmd)
    return out_scene


def concat_and_burn_subtitles(scene_files, scenes, out_file, work_dir):
    list_file = os.path.join(work_dir, "concat.txt")
    with open(list_file, "w") as f:
        for sf in scene_files:
            f.write(f"file '{os.path.abspath(sf)}'\n")

    temp_video = os.path.join(work_dir, "temp_video.mp4")
    run_ffmpeg([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_file, "-c", "copy", temp_video
    ])

    ass_file = os.path.join(work_dir, "captions.ass")
    write_ass_file(scenes, work_dir, ass_file)

    # libass subtitles burn
    run_ffmpeg([
        "ffmpeg", "-y",
        "-i", temp_video,
        "-vf", f"ass={ass_file}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "copy",
        out_file
    ])


def make_thumbnail(title, out_jpg):
    w, h = (1280, 720)
    img = Image.new("RGB", (w, h), (10, 20, 35))
    draw = ImageDraw.Draw(img)
    font = find_devanagari_font(60)
    lines = textwrap.wrap(title, width=28)[:3]
    y = 180
    for line in lines:
        draw.text((70, y), line, font=font, fill=(255, 255, 255))
        y += 90
    small = find_devanagari_font(36)
    draw.text((70, 620), "BLUEPRINT BOT • Commercial Fitout Insights", font=small, fill=(120, 190, 255))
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
        description += "\n\nStock footage provided by Coverr & Mixkit."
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
    make_thumbnail(meta["title"], thumb_path)

    print("Final video ready:", final_path, os.path.getsize(final_path), "bytes")

    if DRY_RUN:
        print("DRY_RUN=true -> skipping YouTube upload. Download artifact to inspect.")
        return

    vid = upload_youtube(final_path, meta, thumb_path)
    print("DONE. Video ID:", vid)


if __name__ == "__main__":
    main()
