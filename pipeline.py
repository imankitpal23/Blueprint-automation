import asyncio
import glob
import json
import os
import random
import re
import subprocess
import textwrap

import edge_tts
import requests
from PIL import Image, ImageDraw, ImageFont
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

CONFIG = json.load(open("config.json", encoding="utf-8"))

GEMINI_KEY = os.environ["GEMINI_API_KEY"]
PIXABAY_KEY = os.environ["PIXABAY_API_KEY"]
CLIENT_ID = os.environ["YOUTUBE_CLIENT_ID"]
CLIENT_SECRET = os.environ["YOUTUBE_CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["YOUTUBE_REFRESH_TOKEN"]

FORMAT = os.environ.get("FORMAT", "short").lower()
DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"
TOPIC = os.environ.get("TOPIC", "").strip()

WIDTH, HEIGHT = (1080, 1920) if FORMAT == "short" else (1920, 1080)
TARGET_FPS = 30


def run(cmd):
    print("CMD:", " ".join(cmd))
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def pick_topic():
    if TOPIC:
        return TOPIC
    topics = CONFIG["default_topics"]
    return random.choice(topics)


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
Avoid generic filler. Give specific numbers, checklists and practical examples.

Topic: {topic}

{structure}

Return ONLY valid JSON (no markdown fences) in this exact format:
{{
  "title": "Catchy Hinglish title (max 90 chars)",
  "description": "SEO description in Hinglish with hashtags and disclaimer that visuals are stock/AI assisted",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "scenes": [
    {{
      "narration": "Spoken Hinglish line in Devanagari Hindi + English technical words",
      "visual_query": "short English stock video search query (2-3 words)"
    }}
  ]
}}
"""


def call_gemini(topic):
    prompt = build_prompt(topic)
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{CONFIG['gemini_model']}:generateContent?key={GEMINI_KEY}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 4096},
    }
    r = requests.post(url, json=payload, timeout=90)
    if r.status_code != 200:
        raise RuntimeError(f"Gemini error {r.status_code}: {r.text[:500]}")
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise RuntimeError(f"Invalid JSON from Gemini: {text[:300]}")
    data = json.loads(m.group(0))
    if not data.get("scenes"):
        raise RuntimeError("No scenes in Gemini output")
    return data


async def tts_scene(text, out_mp3):
    comm = edge_tts.Communicate(text, CONFIG["tts_voice"], rate=CONFIG["tts_rate"])
    await comm.save(out_mp3)


def audio_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path
    ]).decode().strip()
    return float(out)


def fetch_pixabay_video(query):
    queries = [query] + CONFIG["pixabay_fallback_queries"]
    for q in queries:
        try:
            url = "https://pixabay.com/api/videos/"
            params = {
                "key": PIXABAY_KEY,
                "q": q,
                "video_type": "all",
                "per_page": 5,
                "safesearch": "true",
            }
            r = requests.get(url, params=params, timeout=30)
            if r.status_code != 200:
                continue
            hits = r.json().get("hits", [])
            random.shuffle(hits)
            for hit in hits:
                vids = hit.get("videos", {})
                for size in ("large", "medium", "small"):
                    link = vids.get(size, {}).get("url")
                    if link:
                        return link
        except Exception as e:
            print("Pixabay fetch failed:", e)
    return None


def download_file(url, out_path):
    try:
        r = requests.get(url, timeout=60, stream=True)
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
        "/usr/share/fonts/**/*Devanagari*.ttf",
        "/usr/share/fonts/**/*Lohit*Devanagari*.ttf",
        "/usr/share/fonts/**/*NotoSans*.ttf",
        "/usr/share/fonts/**/*DejaVuSans-Bold.ttf",
    ]
    for p in patterns:
        found = glob.glob(p, recursive=True)
        if found:
            try:
                return ImageFont.truetype(found[0], size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_caption_png(text, out_png, is_short=True):
    img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_size = 58 if is_short else 62
    font = find_devanagari_font(font_size)
    max_chars = 24 if is_short else 52
    lines = textwrap.wrap(text, width=max_chars)[:4]
    line_h = int(font_size * 1.35)
    total_h = line_h * len(lines) + 50
    box_top = HEIGHT - total_h - (260 if is_short else 120)
    draw.rounded_rectangle(
        [50, box_top, WIDTH - 50, box_top + total_h],
        radius=24, fill=(0, 0, 0, 175)
    )
    y = box_top + 25
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        x = (WIDTH - (bbox[2] - bbox[0])) // 2
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))
        y += line_h
    img.save(out_png)


def make_fallback_bg(out_png, query):
    img = Image.new("RGB", (WIDTH, HEIGHT), (12, 22, 38))
    draw = ImageDraw.Draw(img)
    step = 90
    for x in range(0, WIDTH, step):
        draw.line([(x, 0), (x, HEIGHT)], fill=(24, 44, 70), width=1)
    for y in range(0, HEIGHT, step):
        draw.line([(0, y), (WIDTH, y)], fill=(24, 44, 70), width=1)
    font = find_devanagari_font(52)
    draw.text((70, HEIGHT // 2 - 40), f"Blueprint BOT\n{query}", font=font, fill=(140, 190, 255))
    img.save(out_png)


def render_scene(idx, scene, work_dir):
    audio_path = os.path.join(work_dir, f"audio_{idx}.mp3")
    asyncio.run(tts_scene(scene["narration"], audio_path))
    dur = max(audio_duration(audio_path), 2.0)

    clip_path = os.path.join(work_dir, f"clip_{idx}.mp4")
    video_url = fetch_pixabay_video(scene.get("visual_query", "construction"))
    has_clip = download_file(video_url, clip_path) if video_url else False

    caption_png = os.path.join(work_dir, f"caption_{idx}.png")
    make_caption_png(scene["narration"], caption_png, is_short=(FORMAT == "short"))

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
            "-i", caption_png,
            "-filter_complex",
            f"[0:v]{scale_crop}[bg];[bg][2:v]overlay=0:0[v]",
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
            "-i", caption_png,
            "-filter_complex",
            f"[0:v]{scale_crop}[bg];[bg][2:v]overlay=0:0[v]",
            "-map", "[v]", "-map", "1:a",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", out_scene
        ]
    run(cmd)
    return out_scene


def concat_scenes(scene_files, out_file, work_dir):
    list_file = os.path.join(work_dir, "concat.txt")
    with open(list_file, "w") as f:
        for sf in scene_files:
            f.write(f"file '{os.path.abspath(sf)}'\n")
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", out_file])


def make_thumbnail(title, out_jpg):
    img = Image.new("RGB", (1280, 720), (10, 20, 35))
    draw = ImageDraw.Draw(img)
    font = find_devanagari_font(64)
    lines = textwrap.wrap(title, width=28)[:3]
    y = 180
    for line in lines:
        draw.text((70, y), line, font=font, fill=(255, 255, 255))
        y += 95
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
    if FORMAT == "short":
        if "#Shorts" not in title and "#shorts" not in title.lower():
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
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True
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
    concat_scenes(scene_files, final_path, "work")

    thumb_path = os.path.join("work", "thumbnail.jpg")
    make_thumbnail(meta["title"], thumb_path)

    print("Final video ready:", final_path, os.path.getsize(final_path), "bytes")

    if DRY_RUN:
        print("DRY_RUN=true -> skipping YouTube upload.")
        return

    vid = upload_youtube(final_path, meta, thumb_path)
    print("DONE. Video ID:", vid)


if __name__ == "__main__":
    main()
