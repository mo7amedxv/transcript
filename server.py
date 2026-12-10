import os
import math
import uuid
import subprocess
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from groq import Groq

app = FastAPI(title="Verbatim AI Transcriber Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# اقرأ المفتاح من متغير البيئة فقط؛ لا تضع مفاتيح حقيقية داخل الملفات.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR = os.path.join(BASE_DIR, "temp_files")
os.makedirs(TEMP_DIR, exist_ok=True)


@app.get("/")
def serve_frontend():
    html_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return JSONResponse(status_code=404, content={"error": "index.html not found"})


def get_audio_duration(file_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return float(result.stdout.strip() or 0.0)


def build_prompt(custom_terms: str) -> str:
    base = (
        "تفريغ حرفي كامل لمحاضرة باللهجة المصرية أو العربية الفصحى مع الإنجليزية. "
        "اكتب الكلمات الإنجليزية والمصطلحات العلمية بحروفها اللاتينية دون ترجمة أو تعريب. "
        "لا تلخص ولا تحذف."
    )
    if custom_terms and custom_terms.strip():
        return f"{base} المصطلحات: {custom_terms.strip()}"
    return base


def clean_verbatim_text(text: str) -> str:
    fillers = ["آه", "أمم", "يعني", "إيه", "طيب"]
    words = text.split()
    cleaned = []
    for w in words:
        stripped = w.strip("،.؟! ")
        if stripped in fillers and len(words) > 4:
            continue
        if cleaned and cleaned[-1].strip("،.؟! ") == stripped:
            continue
        cleaned.append(w)
    return " ".join(cleaned).strip()


@app.post("/api/transcribe")
async def transcribe_media(
    file: UploadFile = File(...),
    language: str = Form("ar-en"),
    level: str = Form("verbatim"),
    custom_terms: str = Form(""),
):
    if not client or not GROQ_API_KEY:
        return JSONResponse(
            status_code=400,
            content={"error": "GROQ_API_KEY environment variable is not configured on the server."},
        )

    job_id = uuid.uuid4().hex[:8]
    safe_name = os.path.basename(file.filename or "lecture.mp4")
    input_path = os.path.join(TEMP_DIR, f"{job_id}_{safe_name}")
    audio_path = os.path.join(TEMP_DIR, f"{job_id}_audio.mp3")

    try:
        with open(input_path, "wb") as f:
            f.write(await file.read())

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                input_path,
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-b:a",
                "48k",
                audio_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        duration = get_audio_duration(audio_path)
        chunk_length = 600  # 10 دقائق لكل مقطع
        total_chunks = max(1, math.ceil(duration / chunk_length))
        prompt_text = build_prompt(custom_terms)

        lang_param = None
        if language == "ar":
            lang_param = "ar"
        elif language == "en":
            lang_param = "en"

        all_segments = []
        idx_counter = 1

        for i in range(total_chunks):
            start_offset = i * chunk_length
            chunk_path = os.path.join(TEMP_DIR, f"{job_id}_chunk_{i}.mp3")

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    audio_path,
                    "-ss",
                    str(start_offset),
                    "-t",
                    str(chunk_length),
                    "-c",
                    "copy",
                    chunk_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            with open(chunk_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    file=(f"chunk_{i}.mp3", audio_file.read()),
                    model="whisper-large-v3",
                    prompt=prompt_text,
                    response_format="verbose_json",
                    language=lang_param,
                    temperature=0.0,
                )

            raw_segments = getattr(transcription, "segments", None) or []
            if raw_segments:
                for seg in raw_segments:
                    seg_dict = seg if isinstance(seg, dict) else seg.model_dump()
                    text_val = (seg_dict.get("text") or "").strip()
                    if not text_val:
                        continue
                    if level == "clean":
                        text_val = clean_verbatim_text(text_val)
                    avg_logprob = seg_dict.get("avg_logprob", 0.0)
                    all_segments.append(
                        {
                            "id": f"seg-{idx_counter}",
                            "start": round(float(seg_dict.get("start", 0.0)) + start_offset, 2),
                            "end": round(float(seg_dict.get("end", 0.0)) + start_offset, 2),
                            "text": text_val,
                            "lowConfidence": bool(avg_logprob is not None and avg_logprob < -0.7),
                        }
                    )
                    idx_counter += 1
            else:
                text_val = (getattr(transcription, "text", "") or "").strip()
                if text_val:
                    if level == "clean":
                        text_val = clean_verbatim_text(text_val)
                    all_segments.append(
                        {
                            "id": f"seg-{idx_counter}",
                            "start": round(float(start_offset), 2),
                            "end": round(float(min(duration, start_offset + chunk_length)), 2),
                            "text": text_val,
                            "lowConfidence": False,
                        }
                    )
                    idx_counter += 1

            if os.path.exists(chunk_path):
                os.remove(chunk_path)

        return {"segments": all_segments, "duration": duration}

    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})
    finally:
        for p in (input_path, audio_path):
            if os.path.exists(p):
                os.remove(p)


@app.post("/api/transcribe-segment")
async def transcribe_single_segment(
    file: UploadFile = File(...),
    start: float = Form(0.0),
    end: float = Form(30.0),
    language: str = Form("ar-en"),
    custom_terms: str = Form(""),
):
    if not client or not GROQ_API_KEY:
        return JSONResponse(
            status_code=400,
            content={"error": "GROQ_API_KEY environment variable is not configured on the server."},
        )

    job_id = uuid.uuid4().hex[:8]
    safe_name = os.path.basename(file.filename or "lecture.mp4")
    input_path = os.path.join(TEMP_DIR, f"{job_id}_{safe_name}")
    clip_path = os.path.join(TEMP_DIR, f"{job_id}_clip.mp3")
    seg_duration = max(1.0, float(end) - float(start))

    try:
        with open(input_path, "wb") as f:
            f.write(await file.read())

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                input_path,
                "-ss",
                str(max(0.0, float(start))),
                "-t",
                str(seg_duration),
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-b:a",
                "48k",
                clip_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        lang_param = "ar" if language == "ar" else ("en" if language == "en" else None)
        with open(clip_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=("clip.mp3", audio_file.read()),
                model="whisper-large-v3",
                prompt=build_prompt(custom_terms),
                response_format="verbose_json",
                language=lang_param,
                temperature=0.0,
            )

        text_val = (getattr(transcription, "text", "") or "").strip()
        return {"text": text_val, "start": float(start), "end": float(end)}

    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})
    finally:
        for p in (input_path, clip_path):
            if os.path.exists(p):
                os.remove(p)