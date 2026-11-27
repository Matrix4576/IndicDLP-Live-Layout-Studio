"""IndicDLP Live Layout Studio.

Upload a document page, watch a scan sweep over it, then see every IndicDLP model detect
layout regions one box at a time, live in the browser. Region names can be shown in English
or any of 11 Indic languages, and models can be fused for higher recall.

Run:  python -m streamlit run app.py
"""
from __future__ import annotations

import base64
import asyncio
import collections
from datetime import datetime, timedelta
import hashlib
import io
import json
import math
import os
import time
import threading
import uuid
import urllib.request
from dataclasses import dataclass
from html import escape
from pathlib import Path
from gemini_scheduler import GeminiRequestScheduler

import streamlit as st
import streamlit.components.v1 as components
import cv2
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

from i18n import LANGS, label as tr

ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner=False)
def _batch_job_store() -> tuple[dict[str, dict], threading.Lock, threading.Lock, GeminiRequestScheduler]:
    """Keep worker state, inference locks, and OCR pacing across script reruns."""
    return {}, threading.Lock(), threading.Lock(), GeminiRequestScheduler(max_concurrent=3)


BATCH_JOBS, BATCH_JOBS_LOCK, MODEL_INFERENCE_LOCK, GEMINI_SCHEDULER = _batch_job_store()
load_dotenv(ROOT / ".env")
WEIGHTS = ROOT / "weights"
ESPCN_MODEL = ROOT / "ESPCN_x2.pb"
EXAMPLE_DIRS = [ROOT / "data" / "examples", ROOT / "fig" / "images"]
annotation_view = components.declare_component("indicdlp_annotation_view", path=str(ROOT / "annotation_view"))
ZENODO = "https://zenodo.org/records/15881917/files/{}?download=1"
DEFAULTS = dict(conf=0.35, iou=0.70, imgsz=1024, speed="Normal", boost=True, fuse=True, lang="en",
                gemini_model="Gemini 3.1 Flash-Lite")

st.set_page_config(page_title="IndicDLP Live Layout Studio", layout="wide")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    blurb: str
    file: str
    kind: str  # "yolo" | "doclayout" | "fusion"
    map: str
    size: int  # expected file size in bytes, used to reject partial downloads


MODELS = {
    "yolov10x": ModelSpec("yolov10x", "YOLOv10x", "Best single-model accuracy, pretrained on UED-mini then fine-tuned on IndicDLP.",
                          "md2_PT_indicdlp_FT.pt", "yolo", "57.7", 64280114),
    "doclayout": ModelSpec("doclayout", "DocLayout-YOLO", "Document-specialised YOLOv10 variant with global-to-local perception.",
                           "doclayout_yolo_indicdlp.pt", "doclayout", "54.5", 161475350),
}
FUSION = ModelSpec("fusion", "Ensemble Fusion", "All models voting together: boxes from every model merged with weighted box fusion.",
                   "", "fusion", "-", 0)

MODEL_CLASS_NAMES = [
    "advertisement", "answer", "author", "chapter-title", "contact-info", "dateline", "figure", "figure-caption",
    "first-level-question", "flag", "folio", "footer", "footnote", "formula", "header", "headline", "index", "jumpline",
    "options", "ordered-list", "page-number", "paragraph", "placeholder-text", "quote", "reference",
    "second-level-question", "section-title", "sidebar", "sub-headline", "sub-ordered-list", "sub-section-title",
    "subsub-ordered-list", "subsub-section-title", "sub-unordered-list", "subsub-headline", "subsub-unordered-list",
    "table", "table-caption", "table-of-contents", "third-level-question", "unordered-list", "website-link",
]
GROUPS: list[tuple[str, dict[str, str]]] = [
    ("Headlines", {"headline": "#22c55e"}),
    ("Subtitles", {"subtitle": "#f97316"}),
    ("Body / Text", {"paragraph": "#3b82f6"}),
    ("Images", {"image": "#06b6d4"}),
    ("Captions", {"caption": "#67e8f9"}),
]
COLORS = {name: col for _, members in GROUPS for name, col in members.items()}

HEADLINE_CLASSES = {"headline"}
SUBTITLE_CLASSES = {"sub-headline", "subsub-headline", "chapter-title", "section-title",
                    "sub-section-title", "subsub-section-title"}
IMAGE_CLASSES = {"figure", "table", "formula", "flag"}
CAPTION_CLASSES = {"figure-caption", "table-caption"}
NON_TEXT_CLASSES = {"image"}
JSON_LABELS = {"headline": "Headline", "subtitle": "Subtitle", "paragraph": "BodyText",
               "image": "Image", "caption": "Caption"}


def normalized_label(source_label: str) -> str:
    if source_label in HEADLINE_CLASSES:
        return "headline"
    if source_label in SUBTITLE_CLASSES:
        return "subtitle"
    if source_label in IMAGE_CLASSES:
        return "image"
    if source_label in CAPTION_CLASSES:
        return "caption"
    if source_label == "advertisement":
        return "image"
    return "paragraph"


def color_of(det_or_name) -> str:
    name = det_or_name["label"] if isinstance(det_or_name, dict) else det_or_name
    return COLORS.get(name, "#ffffff")


def display_label(lang: str, label: str) -> str:
    translation_key = {"subtitle": "section-title", "image": "figure"}.get(label, label)
    return tr(lang, translation_key)


def rgb(hexcol: str) -> tuple[int, int, int]:
    return int(hexcol[1:3], 16), int(hexcol[3:5], 16), int(hexcol[5:7], 16)


@st.cache_resource(show_spinner=False)
def get_font(size: int):
    for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def device_name() -> str:
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def model_status(spec: ModelSpec) -> tuple[bool, str]:
    path = WEIGHTS / spec.file
    if not path.exists():
        return False, "Weights not downloaded."
    if path.stat().st_size < spec.size:
        return False, "Weights incomplete (download still running or interrupted)."
    return True, ""


@st.cache_resource(show_spinner=False)
def load_model(key: str, device: str):
    spec = MODELS[key]
    path = str(WEIGHTS / spec.file)
    if spec.kind == "yolo":
        from ultralytics import YOLO
        return YOLO(path)
    if spec.kind == "doclayout":
        from doclayout_yolo import YOLOv10
        return YOLOv10(path)
    raise ValueError(f"Unsupported model type: {spec.kind}")


def predict_once(key: str, image: Image.Image, conf: float, iou: float, imgsz: int, device: str) -> list[dict]:
    model = load_model(key, device)
    spec = MODELS[key]
    dets: list[dict] = []
    if spec.kind in ("yolo", "doclayout"):
        import numpy as np
        bgr = np.ascontiguousarray(np.array(image.convert("RGB"))[:, :, ::-1])  # ultralytics expects BGR arrays
        res = list(model.predict(bgr, imgsz=imgsz, conf=conf, iou=iou,
                                 device=0 if device.startswith("cuda") else "cpu", verbose=False))[0]
        names = res.names #type: ignore
        for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()): #type: ignore
            source_label = names[int(k)]
            dets.append(dict(box=(x1, y1, x2, y2), conf=float(c), cls=int(k),
                             source_label=source_label, label=normalized_label(source_label)))
    return dets


def fuse(det_lists: list[list[dict]], size: tuple[int, int], conf: float, iou_thr: float = 0.55) -> list[dict]:
    """Weighted box fusion across several detection lists (scales or models)."""
    from ensemble_boxes import weighted_boxes_fusion
    w, h = size
    boxes, scores, labels = [], [], []
    for dets in det_lists:
        boxes.append([[min(max(v / s, 0.0), 1.0) for v, s in zip(d["box"], (w, h, w, h))] for d in dets] or [[0, 0, 0, 0]])
        scores.append([d["conf"] for d in dets] or [0.0])
        labels.append([d["cls"] for d in dets] or [0])
    fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, iou_thr=iou_thr, skip_box_thr=conf, conf_type="max")
    out = []
    for (x1, y1, x2, y2), s, k in zip(fb, fs, fl):
        k = int(k)
        source_label = MODEL_CLASS_NAMES[k]
        out.append(dict(box=(x1 * w, y1 * h, x2 * w, y2 * h), conf=float(s), cls=k,
                        source_label=source_label, label=normalized_label(source_label)))
    return out


def reading_order(dets: list[dict]) -> list[dict]:
    return sorted(dets, key=lambda d: (round(d["box"][1] / 40), d["box"][0]))


def box_area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def overlap_metrics(a, b) -> tuple[float, float]:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a, area_b = box_area(a), box_area(b)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0, intersection / area_a if area_a else 0.0


def prune_redundant_detections(dets: list[dict]) -> list[dict]:
    """Prefer semantic parent regions and discard redundant nested/duplicate boxes."""
    priority = {"image": 0, "advertisement": 0, "headline": 1, "subtitle": 1, "caption": 1, "paragraph": 2}
    ordered = sorted(dets, key=lambda d: (priority.get(d["label"], 2), -float(d["conf"]), -box_area(d["box"])))
    kept: list[dict] = []
    for candidate in ordered:
        drop = False
        candidate_box = candidate["box"]
        candidate_area = box_area(candidate_box)
        for parent in kept:
            parent_box = parent["box"]
            iou, candidate_covered = overlap_metrics(candidate_box, parent_box)
            parent_area = box_area(parent_box)
            parent_priority = priority.get(parent["label"], 2)
            candidate_priority = priority.get(candidate["label"], 2)

            # A detected illustration, table, formula, or advert owns its interior.
            if parent["label"] in NON_TEXT_CLASSES and candidate_covered >= 0.88:
                drop = True
                break
            # Avoid treating a near-identical figure/headline region as a paragraph.
            if candidate["label"] == "paragraph" and parent["label"] in NON_TEXT_CLASSES and iou >= 0.62:
                drop = True
                break
            # Keep a specific heading/caption instead of a nested generic paragraph.
            if (candidate["label"] == "paragraph" and parent["label"] in {"headline", "subtitle", "caption"}
                    and candidate_covered >= 0.88):
                drop = True
                break
            # Remove nested repeats and very high overlap duplicates across classes.
            if parent["label"] == candidate["label"] and parent_area > candidate_area and candidate_covered >= 0.96:
                drop = True
                break
            if iou >= 0.90 and parent_priority <= candidate_priority:
                drop = True
                break
        if not drop:
            kept.append(candidate)
    return reading_order(kept)


def run_model(key: str, image: Image.Image, cfg: dict, device: str) -> tuple[list[dict], float]:
    with MODEL_INFERENCE_LOCK:
        t0 = time.perf_counter()
        scales = [cfg["imgsz"]]
        if cfg["boost"]:
            scales.append(1280 if cfg["imgsz"] < 1280 else 1024)  # a second scale recovers small / faint regions
        passes = [predict_once(key, image, cfg["conf"], cfg["iou"], s, device) for s in scales]
        dets = fuse(passes, image.size, cfg["conf"], 0.6) if len(passes) > 1 else passes[0]
        dets = prune_redundant_detections(dets)
        return dets, time.perf_counter() - t0


def fit(image: Image.Image, max_w: int = 900) -> tuple[Image.Image, float]:
    s = min(1.0, max_w / image.width)
    return (image.resize((int(image.width * s), int(image.height * s)), Image.Resampling.LANCZOS) if s < 1 else image.copy()), s


def draw_box(canvas: Image.Image, det: dict, scale: float, number: int) -> Image.Image:
    """Colour-coded box with a numbered badge (ASCII only: Indic text is rendered in the browser instead)."""
    base = canvas.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    col = rgb(color_of(det))
    x1, y1, x2, y2 = [v * scale for v in det["box"]]
    d.rectangle([x1, y1, x2, y2], fill=col + (55,), outline=col + (255,), width=2)
    font = get_font(max(10, int(base.width / 85)))
    text = str(number)
    tw = d.textlength(text, font=font)
    d.rectangle([x1, y1, x1 + tw + 8, y1 + font.size + 4], fill=col + (240,))  # type: ignore[attr-defined]
    d.text((x1 + 4, y1 + 1), text, fill=(10, 10, 20, 255), font=font)
    return Image.alpha_composite(base, overlay).convert("RGB")


def annotate_png(image: Image.Image, dets: list[dict]) -> Image.Image:
    """Full-resolution export with English labels (paragraph labels are dropped on busy pages)."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    font = get_font(max(12, int(base.width / 75)))
    dense = len(dets) > 30
    for det in dets:
        col = rgb(color_of(det))
        x1, y1, x2, y2 = det["box"]
        d.rectangle([x1, y1, x2, y2], fill=col + (50,), outline=col + (255,), width=max(2, base.width // 500))
        if dense and det["label"] == "paragraph":
            continue
        text = f'{det["label"]} {det["conf"]:.2f}'
        tw = d.textlength(text, font=font)
        th = font.size + 6  # type: ignore[attr-defined]
        ty = y1 - th if y1 - th > 0 else y1
        d.rectangle([x1, ty, x1 + tw + 10, ty + th], fill=col + (235,))
        d.text((x1 + 5, ty + 2), text, fill=(10, 10, 20, 255), font=font)
    return Image.alpha_composite(base, overlay).convert("RGB")


def crop_bounds(image: Image.Image, box: tuple[float, float, float, float]) -> tuple[int, int, int, int] | None:
    """Round a valid xyxy box outward, clamp it to the source image, and reject empty boxes."""
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    left = max(0, min(image.width, math.floor(x1)))
    top = max(0, min(image.height, math.floor(y1)))
    right = max(0, min(image.width, math.ceil(x2)))
    bottom = max(0, min(image.height, math.ceil(y2)))
    return (left, top, right, bottom) if right > left and bottom > top else None


def image_fingerprint(image: Image.Image) -> str:
    """Identify image content so same-name, same-size uploads do not reuse stale results."""
    digest = hashlib.sha256()
    digest.update(f"{image.mode}:{image.size}".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


@st.cache_resource(show_spinner=False)
def load_espcn():
    """Load the ESPCN x2 model once for the app session."""
    if not ESPCN_MODEL.is_file():
        raise FileNotFoundError(f"ESPCN model not found: {ESPCN_MODEL.name}")
    if not hasattr(cv2, "dnn_superres"):
        raise RuntimeError("ESPCN preview needs OpenCV contrib (dnn_superres). Install opencv-contrib-python.")
    create_model = getattr(cv2.dnn_superres, "DnnSuperResImpl_create", None)
    model = create_model() if create_model else cv2.dnn_superres.DnnSuperResImpl.create()
    model.readModel(str(ESPCN_MODEL))
    model.setModel("espcn", 2)
    return model


@st.cache_data(show_spinner=False, max_entries=2)
def upscale_espcn(image_bytes: bytes, width: int, height: int) -> Image.Image:
    """Return an RGB x2 ESPCN image, caching the result across ordinary reruns."""
    import numpy as np

    rgb = np.frombuffer(image_bytes, dtype=np.uint8).reshape(height, width, 3)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    upscaled_bgr = load_espcn().upsample(bgr)
    upscaled_rgb = cv2.cvtColor(upscaled_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(upscaled_rgb)


GEMINI_OCR_PROMPT = """You are an expert OCR transcription system for Indian-language and other vernacular documents, including historical, degraded, and mixed-script print.

Transcribe only text that is visibly present in the supplied image crop. Identify the script and language from the glyphs, then reproduce the text in that original script. Preserve spelling, vowel signs, diacritics, conjuncts, punctuation, digits, capitalization, word spacing, and line breaks as printed. Follow the script's reading direction and preserve the visible reading order. For mixed-language text, transcribe each part in its own original script.

Do not translate, transliterate, modernize, normalize, correct, expand abbreviations, complete cut-off words, or paraphrase. Do not infer text hidden by blur, crop edges, stains, or damage; omit portions that cannot be read reliably. Use the surrounding visible glyphs only to distinguish ambiguous characters, not to invent missing content.

The detected region category is context only: {region_label}. Do not use it to invent text.

Return only the OCR transcription as plain text. Do not add a title, language name, label, translation, explanation, confidence estimate, quotation marks, markdown, or any other commentary. If no text is readable, return an empty response."""
GEMINI_OCR_MODELS = {
    "Gemini 3.1 Flash-Lite": "gemini-3.1-flash-lite",
    "Gemini 3.8 Flash": "gemini-3.8-flash",
}


def ocr_generation_config(types, max_output_tokens: int,
                          response_mime_type: str | None = None):
    """Build generation options shared by supported Gemini OCR models."""
    options = {"max_output_tokens": max_output_tokens}
    if response_mime_type:
        options["response_mime_type"] = response_mime_type
    return types.GenerateContentConfig(**options)
GEMINI_KEY_NAMES = [
    "GOOGLE_GEMINI_API_KEY_ONE", "GOOGLE_GEMINI_API_KEY_TWO", "GOOGLE_GEMINI_API_KEY_THREE",
    "GOOGLE_GEMINI_API_KEY_FOUR", "GOOGLE_GEMINI_API_KEY_FIVE", "GOOGLE_GEMINI_API_KEY_SIX",
    "GOOGLE_GEMINI_API_KEY_SEVEN",
]


def gemini_api_keys() -> list[tuple[int, str]]:
    """Return configured keys as (display number, secret); never log secret values."""
    names = [*GEMINI_KEY_NAMES[:-1], "GOOGLE_GEMINI_API_KEY_SEVEN", "GOOGLE_GEMIN_API_KEY_SEVEN"]
    keys = []
    for i, name in enumerate(names, 1):
        value = os.getenv(name, "").strip()
        if value and not any(existing == value for _, existing in keys):
            keys.append((min(i, 7), value))
    return keys


def check_gemini_keys() -> list[dict]:
    """Send a paced tiny generation request with each key and report its output or error."""
    keys = gemini_api_keys()
    if not keys:
        print("[Gemini key check] ERROR | no configured API keys", flush=True)
        return [{"key": "none", "status": "missing", "http_code": None}]

    def check_one(item):
        number, secret = item
        started = time.perf_counter()
        print(f"[Gemini key check] START | key={number}/{len(keys)} | prompt=what-is-2+2", flush=True)
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=secret, http_options=types.HttpOptions(
                timeout=60_000, retry_options=types.HttpRetryOptions(attempts=1)
            ))

            def probe(_number: int, _secret: str):
                return client.models.generate_content(
                    model=GEMINI_OCR_MODELS[next(iter(GEMINI_OCR_MODELS))],
                    contents="What is 2 + 2? Reply with only the number.",
                    config=ocr_generation_config(
                        types, 256
                    ),
                )

            response, _used_number, _durations = GEMINI_SCHEDULER.execute(
                [item], probe, retry_window_seconds=10.0
            )
            output = (response.text or "").strip() or "(empty response)"
            candidate = response.candidates[0] if response.candidates else None
            reason = getattr(candidate, "finish_reason", None)
            finish_reason = getattr(reason, "name", str(reason)) if reason is not None else None
            finish_reason = finish_reason.rsplit(".", 1)[-1].upper() if finish_reason else None
            status = "empty response" if output == "(empty response)" else (
                "truncated response" if finish_reason and "MAX_TOKENS" in finish_reason else "available"
            )
            row = {"key": f"{number}/{len(keys)}", "status": status,
                   "http_code": 200, "output": output, "finish_reason": finish_reason,
                   "elapsed_seconds": round(time.perf_counter() - started, 2)}
            print(f"[Gemini key check] OK | key={row['key']} | http_code=200 | output={output!r} | finish_reason={finish_reason} | elapsed={row['elapsed_seconds']}s", flush=True)
            return row
        except Exception as exc:
            code = (getattr(exc, "code", None) or getattr(exc, "status_code", None)
                    or getattr(exc, "last_status_code", None))
            response = getattr(exc, "response", None)
            code = code or getattr(response, "status_code", None)
            if code is not None:
                try: code = int(code)
                except (TypeError, ValueError): pass
            detail = "rate/quota limited" if code == 429 else "invalid/revoked key" if code in (400, 401, 403) else type(exc).__name__
            error = str(exc).replace(secret, "[redacted]").strip() or type(exc).__name__
            error = error[:500]
            row = {"key": f"{number}/{len(keys)}", "status": detail, "http_code": code,
                   "output": f"ERROR: {error}",
                   "elapsed_seconds": round(time.perf_counter() - started, 2)}
            print(f"[Gemini key check] ERROR | key={row['key']} | http_code={code or 'unknown'} | output={row['output']} | elapsed={row['elapsed_seconds']}s", flush=True)
            return row

    # A probe per configured key is retained, but sent one at a time through
    # the same scheduler as OCR so a new Streamlit session cannot create a burst.
    return [check_one(item) for item in keys]


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str):
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60_000,
            retry_options=types.HttpRetryOptions(
                attempts=1
            )
        )
    )


def gemini_ocr(image_jpeg: bytes, region_label: str, model_name: str,
               api_key: str, key_number: int, key_count: int) -> str:
    started = time.perf_counter()
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(
        f"[Gemini OCR] START {timestamp} | key={key_number}/{key_count} | model={model_name} | class={region_label} "
        f"| crop_bytes={len(image_jpeg)}",
        flush=True,
    )
    try:
        from google.genai import types

        client = get_gemini_client(api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=[
                GEMINI_OCR_PROMPT.format(region_label=region_label),
                types.Part.from_bytes(data=image_jpeg, mime_type="image/jpeg"),
            ],
            config=ocr_generation_config(types, 2048, "text/plain"),
        )
        text = (response.text or "").strip()
        elapsed = time.perf_counter() - started
        print(
            f"[Gemini OCR] SUCCESS {datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"| key={key_number}/{key_count} | model={model_name} | class={region_label} | elapsed={elapsed:.2f}s "
            f"| chars={len(text)}",
            flush=True,
        )
        return text
    except Exception as exc:
        message = str(exc)
        if api_key:
            message = message.replace(api_key, "[hidden]")
        elapsed = time.perf_counter() - started
        print(
            f"[Gemini OCR] ERROR {datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"| key={key_number}/{key_count} | model={model_name} | class={region_label} | elapsed={elapsed:.2f}s "
            f"| error={type(exc).__name__}: {message}",
            flush=True,
        )
        raise RuntimeError(f"Gemini OCR failed: {message}") from exc


async def gemini_ocr_async(image_jpeg: bytes, region_label: str, model_name: str,
                          api_key: str, key_number: int, key_count: int) -> str:
    """Send one OCR request through the SDK's native async client."""
    started = time.perf_counter()
    print(
        f"[Gemini OCR] START {datetime.now().astimezone().isoformat(timespec='seconds')} "
        f"| key={key_number}/{key_count} | model={model_name} | class={region_label} "
        f"| crop_bytes={len(image_jpeg)} | async=true",
        flush=True,
    )
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    try:
        response = await client.aio.models.generate_content(
            model=model_name,
            contents=[
                GEMINI_OCR_PROMPT.format(region_label=region_label),
                types.Part.from_bytes(data=image_jpeg, mime_type="image/jpeg"),
            ],
            config=ocr_generation_config(types, 2048, "text/plain"),
        )
        text = (response.text or "").strip()
        print(
            f"[Gemini OCR] SUCCESS {datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"| key={key_number}/{key_count} | model={model_name} | class={region_label} "
            f"| elapsed={time.perf_counter() - started:.2f}s | chars={len(text)} | async=true",
            flush=True,
        )
        return text
    except Exception as exc:
        message = str(exc).replace(api_key, "[hidden]") if api_key else str(exc)
        print(
            f"[Gemini OCR] ERROR {datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"| key={key_number}/{key_count} | model={model_name} | class={region_label} "
            f"| elapsed={time.perf_counter() - started:.2f}s | error={type(exc).__name__}: {message} | async=true",
            flush=True,
        )
        raise RuntimeError(f"Gemini OCR failed: {message}") from exc
    finally:
        try:
            await client.aio.aclose()
        except Exception as close_exc:
            print(f"[Gemini OCR] async client close warning: {type(close_exc).__name__}", flush=True)


def gemini_ocr_with_failover(
    image_jpeg: bytes,
    region_label: str,
    model_name: str,
    keys: list[tuple[int, str]],
    start_index: int = 0,
) -> tuple[str, int, list[float]]:
    """Use the shared paced scheduler; fall back across keys after failures."""
    def request(key_number: int, api_key: str) -> str:
        text = gemini_ocr(image_jpeg, region_label, model_name, api_key, key_number, len(keys))
        if not text.strip():
            raise RuntimeError("Gemini returned an empty transcription")
        return text

    return GEMINI_SCHEDULER.execute(keys, request, start_index=start_index)


async def gemini_ocr_with_failover_async(
    image_jpeg: bytes,
    region_label: str,
    model_name: str,
    keys: list[tuple[int, str]],
    start_index: int = 0,
) -> tuple[str, int, list[float]]:
    """Run native async OCR with the same shared key rotation and quota pacing."""
    async def request(key_number: int, api_key: str) -> str:
        text = await gemini_ocr_async(image_jpeg, region_label, model_name, api_key, key_number, len(keys))
        if not text.strip():
            raise RuntimeError("Gemini returned an empty transcription")
        return text

    return await GEMINI_SCHEDULER.execute_async(keys, request, start_index=start_index)


def region_record_key(result_id: str, model_key: str, index: int) -> str:
    return f"{result_id}:{model_key}:{index}"


def ensure_region_ocr(result_id: str, model_key: str, index: int, detection: dict,
                      bounds: tuple[int, int, int, int], crop: Image.Image,
                      gemini_model: str | None = None) -> dict:
    """Transcribe this detection with key failover and retain its full record."""
    record_key = region_record_key(result_id, model_key, index)
    records = st.session_state.setdefault("region_records", {})
    record = records.get(record_key)
    if record is not None and record.get("ocr", {}).get("status") == "complete":
        return record

    x1, y1, x2, y2 = bounds
    image_buf = io.BytesIO()
    crop.convert("RGB").save(image_buf, format="JPEG", quality=88, optimize=True)
    image_jpeg = image_buf.getvalue()
    model_name = gemini_model or GEMINI_OCR_MODELS[st.session_state.get(
        "gemini_model", next(iter(GEMINI_OCR_MODELS)))]
    record = {
        "region_id": f"{model_key}-{index + 1}",
        "model": model_key,
        "index": index,
        "class": detection["label"],
        "source_class": detection.get("source_label", detection["label"]),
        "confidence": float(detection["conf"]),
        "box_xyxy_px": [x1, y1, x2, y2],
        "crop": {"width_px": crop.width, "height_px": crop.height, "format": "image/jpeg"},
        "ocr": {"attempted": True, "status": "pending", "model": model_name, "text": "", "error": None},
    }
    records[record_key] = record
    try:
        keys = gemini_api_keys()
        if not keys:
            raise RuntimeError("No Gemini API keys found. Check the numbered GOOGLE_GEMINI_API_KEY_* entries in .env.")
        text, key_number, attempts = asyncio.run(gemini_ocr_with_failover_async(
            image_jpeg, detection["label"], model_name, keys, index % len(keys)
        ))
        record["ocr"].update(status="complete", text=text, api_key_number=key_number,
                              attempts=len(attempts))
    except Exception as exc:
        record["ocr"].update(status="error", error=str(exc))
    return record


async def transcribe_regions_async(result_id: str, tasks: list[tuple[str, int, dict, tuple, Image.Image]],
                                   model_name: str, progress=None) -> tuple[int, int, int]:
    """Transcribe independent regions concurrently with a bounded async worker set."""
    keys = gemini_api_keys()
    if not keys:
        raise RuntimeError("No Gemini API keys found. Check the numbered GOOGLE_GEMINI_API_KEY_* entries in .env.")
    records = st.session_state.setdefault("region_records", {})
    pending = []
    skipped = 0
    for model_key, index, detection, bounds, crop in tasks:
        record_key = region_record_key(result_id, model_key, index)
        previous = records.get(record_key)
        if previous and previous.get("ocr", {}).get("status") == "complete":
            skipped += 1
            continue
        x1, y1, x2, y2 = bounds
        image_buf = io.BytesIO()
        crop.convert("RGB").save(image_buf, format="JPEG", quality=88, optimize=True)
        record = {
            "region_id": f"{model_key}-{index + 1}", "model": model_key, "index": index,
            "class": detection["label"], "source_class": detection.get("source_label", detection["label"]),
            "confidence": float(detection["conf"]), "box_xyxy_px": [x1, y1, x2, y2],
            "crop": {"width_px": crop.width, "height_px": crop.height, "format": "image/jpeg"},
            "ocr": {"attempted": True, "status": "pending", "model": model_name, "text": "", "error": None},
        }
        records[record_key] = record
        pending.append((record_key, detection, image_buf.getvalue()))

    completed = errors = 0
    if pending:
        concurrency = min(3, len(pending))
        semaphore = asyncio.Semaphore(concurrency)
        print(f"[Gemini OCR] BATCH start | regions={len(pending)} | concurrency={concurrency} | model={model_name}", flush=True)

        async def transcribe_one(task_number: int, item: tuple[str, dict, bytes]):
            record_key, detection, image_jpeg = item
            async with semaphore:
                try:
                    result = await gemini_ocr_with_failover_async(
                        image_jpeg, detection["label"], model_name, keys, task_number % len(keys)
                    )
                    return record_key, result, None
                except Exception as exc:
                    return record_key, None, exc

        requests = [transcribe_one(number, item) for number, item in enumerate(pending)]
        for done, future in enumerate(asyncio.as_completed(requests), 1):
            try:
                record_key, result, error = await future
                if error is not None:
                    records[record_key]["ocr"].update(status="error", error=str(error))
                    errors += 1
                else:
                    text, key_number, attempts = result # type: ignore
                    records[record_key]["ocr"].update(status="complete", text=text, api_key_number=key_number,
                                                        attempts=len(attempts))
                    completed += 1
            except asyncio.CancelledError:
                raise
            if progress:
                progress.progress(done / len(pending), text=f"Gemini completed {done} of {len(pending)} regions")
        print(f"[Gemini OCR] BATCH done | completed={completed} | errors={errors} | already_processed={skipped}", flush=True)
    return completed, errors, skipped


def build_task_export(task_id: int, image_name: str, source_filename: str | None,
                      page: Image.Image, detections: list[dict], ocr_texts: dict[int, str]) -> dict:
    """Build one task in the existing page JSON schema."""
    json_regions = []
    for number, detection in enumerate(detections, 1):
        x1, y1, x2, y2 = [float(v) for v in detection["box"]]
        ocr_text = ocr_texts.get(number - 1, "") or ""
        json_regions.append({
            "n": number,
            "region_id": f"r{number}",
            "label": JSON_LABELS[detection["label"]],
            "box_xyxy": [x1, y1, x2, y2],
            "box_percent": {
                "x": x1 / page.width * 100,
                "y": y1 / page.height * 100,
                "width": (x2 - x1) / page.width * 100,
                "height": (y2 - y1) / page.height * 100,
                "rotation": 0,
            },
            "ocr_text": ocr_text,
            "ocr_lines": ocr_text.splitlines() if ocr_text else [],
            "origin": None,
        })
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
    return {
        "task_id": task_id,
        "annotation_id": task_id,
        "image": source_filename or f"{image_name}.jpg",
        "width": page.width,
        "height": page.height,
        "created_at": stamp,
        "updated_at": stamp,
        "region_count": len(json_regions),
        "ocr_count": sum(bool(region["ocr_text"]) for region in json_regions),
        "regions": json_regions,
    }


def _batch_eta_seconds(job: dict) -> float | None:
    if job.get("status") in {"complete", "completed_with_errors"}:
        return 0.0
    total_files = max(1, int(job.get("files_total", 0)))
    files_done = int(job.get("files_done", 0))
    layout_pages = int(job.get("layout_pages_done", 0))
    avg_layout = (job.get("layout_seconds_total", 0.0) / layout_pages) if layout_pages else None
    avg_regions = (job.get("regions_total", 0) / layout_pages) if layout_pages else None
    api_attempts = int(job.get("api_attempts", 0))
    avg_api_call = (job.get("api_seconds_total", 0.0) / api_attempts) if api_attempts else None
    regions_tried = int(job.get("ocr_regions_done", 0))
    avg_attempts_per_region = (api_attempts / regions_tried) if regions_tried else 1.0
    workers = max(1, int(job.get("concurrency", 1)))
    avg_region_seconds = (
        avg_api_call * avg_attempts_per_region * 1.25 / workers if avg_api_call is not None else None
    )

    stage = job.get("stage")
    if stage == "layout":
        remaining_pages = max(0, total_files - files_done)
        if avg_layout is None:
            return None
        eta = remaining_pages * avg_layout
        if avg_regions is not None and avg_region_seconds is not None:
            eta += remaining_pages * avg_regions * avg_region_seconds
        return eta
    if stage == "ocr":
        future_pages = max(0, total_files - files_done - 1)
        current_regions_left = max(
            0, int(job.get("current_regions", 0)) - int(job.get("current_regions_done", 0))
        )
        if avg_region_seconds is None and current_regions_left:
            return None
        eta = current_regions_left * (avg_region_seconds or 0.0)
        if future_pages:
            if avg_layout is None:
                return None
            eta += future_pages * avg_layout
            if avg_regions is not None and avg_region_seconds is not None:
                eta += future_pages * avg_regions * avg_region_seconds
        return eta
    return None


def _update_batch_job(job_id: str, **updates) -> None:
    with BATCH_JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if job is None:
            return
        job.update(updates)
        job["eta_seconds"] = _batch_eta_seconds(job)


def _record_batch_region(job_id: str, attempt_seconds: list[float],
                         file_name: str, region_number: int, error: str | None) -> None:
    with BATCH_JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if job is None:
            return
        job["api_seconds_total"] += sum(attempt_seconds)
        job["api_attempts"] += len(attempt_seconds)
        job["ocr_regions_done"] += 1
        job["regions_done"] += 1
        job["current_regions_done"] += 1
        if error:
            job["failed_regions"] += 1
            job["region_failures"].append({
                "file": file_name,
                "region": region_number,
                "error": error[:300],
            })
        else:
            job["successful_regions"] += 1
        job["avg_api_call_seconds"] = (
            job["api_seconds_total"] / job["api_attempts"] if job["api_attempts"] else None
        )
        job["eta_seconds"] = _batch_eta_seconds(job)


def _batch_detect_page(page: Image.Image, cfg: dict, device: str) -> tuple[list[dict], float, list[str]]:
    results: dict[str, dict] = {}
    warnings = []
    started = time.perf_counter()
    for key in cfg["models"]:
        try:
            detections, elapsed = run_model(key, page, cfg, device)
            results[key] = {"dets": detections, "elapsed": elapsed}
        except Exception as exc:  # keep the batch moving if one model fails
            warnings.append(f"{MODELS[key].title}: {type(exc).__name__}: {exc}")
    if not results:
        raise RuntimeError("All selected layout models failed. " + "; ".join(warnings))

    if cfg["fuse"] and len(results) >= 2:
        try:
            fuse_started = time.perf_counter()
            detections = fuse([row["dets"] for row in results.values()], page.size, cfg["conf"], 0.55)
            detections = prune_redundant_detections(detections)
            results["fusion"] = {
                "dets": detections,
                "elapsed": sum(row["elapsed"] for row in results.values()) + time.perf_counter() - fuse_started,
            }
        except Exception as exc:
            warnings.append(f"Ensemble fusion: {type(exc).__name__}: {exc}")

    selected_key = "fusion" if "fusion" in results else next(iter(results))
    return results[selected_key]["dets"], time.perf_counter() - started, warnings


async def _batch_transcribe_regions(job_id: str, file_name: str,
                                    regions: list[tuple[int, dict, tuple, Image.Image]],
                                    model_name: str, keys: list[tuple[int, str]]) -> tuple[dict[int, str], list[dict]]:
    if not regions:
        return {}, []

    pending = []
    for number, (detection_index, detection, _bounds, crop) in enumerate(regions):
        buffer = io.BytesIO()
        crop.convert("RGB").save(buffer, format="JPEG", quality=88, optimize=True)
        pending.append((detection_index, detection, buffer.getvalue(), number % len(keys)))

    transcriptions: dict[int, str] = {}
    region_errors: list[dict] = []
    concurrency = min(3, len(pending))
    semaphore = asyncio.Semaphore(concurrency)

    async def transcribe_one(item):
        detection_index, detection, image_jpeg, start_index = item
        async with semaphore:
            try:
                result = await gemini_ocr_with_failover_async(
                    image_jpeg, detection["label"], model_name, keys, start_index
                )
                return detection_index, result, None
            except Exception as exc:  # noqa: BLE001 - retain the page and report this region
                return detection_index, None, exc

    requests = [transcribe_one(item) for item in pending]
    for future in asyncio.as_completed(requests):
        detection_index, result, error = await future
        if error is not None:
            attempt_seconds = getattr(error, "attempt_seconds", [])
            message = f"{type(error).__name__}: {error}"[:300]
            region_errors.append({"region": detection_index + 1, "error": message})
            _record_batch_region(job_id, attempt_seconds, file_name, detection_index + 1, message)
        else:
            text, _key_number, attempt_seconds = result # type: ignore
            transcriptions[detection_index] = text
            _record_batch_region(job_id, attempt_seconds, file_name, detection_index + 1, None)
    return transcriptions, region_errors


def _run_batch_job(job_id: str, files: list[dict], cfg: dict, model_name: str,
                   keys: list[tuple[int, str]]) -> None:
    task_exports = []
    file_errors: list[dict] = []
    file_warnings: list[dict] = []
    outcomes: list[dict] = []
    page_json_files: list[tuple[str, str]] = []
    try:
        if not keys:
            raise RuntimeError("No Gemini API keys are configured.")
        device = device_name()
        _update_batch_job(job_id, status="running", stage="layout", message="Starting layout detection", device=device)
        for position, item in enumerate(files, 1):
            file_name = item["name"]
            _update_batch_job(job_id, stage="layout", current_file=file_name,
                              current_file_number=position, current_regions=0,
                              current_regions_done=0, message=f"Detecting layout: {file_name}")
            try:
                with Image.open(io.BytesIO(item["data"])) as opened:
                    page = opened.convert("RGB")
                detections, layout_elapsed, warnings = _batch_detect_page(page, cfg, device)
                regions = []
                for detection_index, detection in enumerate(detections):
                    if detection["label"] == "image":
                        continue
                    bounds = crop_bounds(page, detection["box"])
                    crop = page.crop(bounds) if bounds else None
                    if bounds is not None and crop is not None:
                        regions.append((detection_index, detection, bounds, crop))

                with BATCH_JOBS_LOCK:
                    job = BATCH_JOBS[job_id]
                    job["layout_pages_done"] += 1
                    job["layout_seconds_total"] += layout_elapsed
                    job["regions_total"] += len(regions)
                    job["current_regions"] = len(regions)
                    job["current_regions_done"] = 0
                    job["concurrency"] = max(1, min(3, len(keys), len(regions)))
                    job["stage"] = "ocr"
                    job["message"] = f"Transcribing {len(regions)} regions: {file_name}"
                    job["eta_seconds"] = _batch_eta_seconds(job)

                ocr_texts, region_errors = asyncio.run(
                    _batch_transcribe_regions(job_id, file_name, regions, model_name, keys)
                )
                task_export = build_task_export(
                    position, Path(file_name).stem, file_name, page, detections, ocr_texts
                )
                task_exports.append(task_export)
                json_path = batch_json_filename(position, file_name)
                page_json_files.append((json_path, json.dumps(task_export, indent=2, ensure_ascii=False)))
                if warnings:
                    file_warnings.append({"file": file_name, "warnings": warnings})
                outcome = {
                    "file": file_name,
                    "status": "completed_with_errors" if region_errors or warnings else "complete",
                    "task_id": position,
                    "json_file": json_path,
                    "region_count": len(detections),
                    "ocr_regions": len(regions),
                    "transcribed_regions": len(ocr_texts),
                    "region_errors": region_errors,
                    "warnings": warnings,
                }
                outcomes.append(outcome)
                with BATCH_JOBS_LOCK:
                    job = BATCH_JOBS[job_id]
                    job["files_done"] += 1
                    job["current_regions"] = 0
                    job["current_regions_done"] = 0
                    job["stage"] = "layout" if position < len(files) else "finalizing"
                    job["message"] = f"Prepared {file_name}"
                    job["file_warnings"] = list(file_warnings)
                    job["eta_seconds"] = _batch_eta_seconds(job)
            except Exception as exc:  # continue after an unreadable file or model error
                error_message = f"{type(exc).__name__}: {exc}"[:300]
                file_errors.append({"file": file_name, "error": error_message})
                outcomes.append({"file": file_name, "status": "failed", "error": error_message})
                with BATCH_JOBS_LOCK:
                    job = BATCH_JOBS[job_id]
                    job["files_done"] += 1
                    job["failed_files"] = len(file_errors)
                    job["file_errors"] = list(file_errors)
                    job["current_regions"] = 0
                    job["current_regions_done"] = 0
                    job["stage"] = "layout" if position < len(files) else "finalizing"
                    job["message"] = f"Skipped {file_name}: {file_errors[-1]['error']}"
                    job["eta_seconds"] = _batch_eta_seconds(job)

        manifest = {
            "batch_id": job_id,
            "files_total": len(files),
            "files_completed": sum(item.get("status") == "complete" for item in outcomes),
            "files_with_issues": sum(item.get("status") == "completed_with_errors" for item in outcomes),
            "files_failed": sum(item.get("status") == "failed" for item in outcomes),
            "files": outcomes,
        }
        archive_bytes = build_batch_archive(page_json_files, manifest)
        with BATCH_JOBS_LOCK:
            job = BATCH_JOBS[job_id]
            status = "completed_with_errors" if job["failed_regions"] or file_errors or file_warnings else "complete"
            job.update(
                status=status,
                stage="complete",
                message="Batch ready for download",
                files_done=len(files),
                successful_files=len(task_exports),
                failed_files=len(file_errors),
                file_errors=file_errors,
                file_warnings=file_warnings,
                file_outcomes=outcomes,
                export_zip=archive_bytes,
                export_zip_name=f"batch_annotations_{job_id[:8]}.zip",
                export_json=json.dumps(task_exports, indent=2, ensure_ascii=False),
            )
            job["eta_seconds"] = 0.0
    except Exception as exc:  # noqa: BLE001 - surface unexpected batch-level failures
        _update_batch_job(job_id, status="failed", stage="failed",
                          message=f"Batch failed: {type(exc).__name__}: {exc}"[:500])


def start_batch_job(files: list[dict], cfg: dict, model_name: str) -> str:
    job_id = uuid.uuid4().hex
    keys = gemini_api_keys()
    with BATCH_JOBS_LOCK:
        BATCH_JOBS[job_id] = {
            "status": "queued", "stage": "queued", "message": "Queued for processing",
            "files_total": len(files), "files_done": 0, "successful_files": 0, "failed_files": 0,
            "regions_total": 0, "regions_done": 0, "successful_regions": 0, "failed_regions": 0,
            "current_regions": 0, "current_regions_done": 0, "current_file": "",
            "layout_pages_done": 0, "layout_seconds_total": 0.0,
            "api_seconds_total": 0.0, "api_attempts": 0, "ocr_regions_done": 0,
            "avg_api_call_seconds": None, "eta_seconds": None,
            "concurrency": max(1, min(3, len(keys))), "region_failures": [], "file_errors": [], "file_warnings": [],
            "export_json": None,
        }
    worker = threading.Thread(
        target=_run_batch_job,
        args=(job_id, files, dict(cfg), model_name, keys),
        name=f"batch-{job_id[:8]}",
        daemon=True,
    )
    worker.start()
    return job_id


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


@st.fragment(run_every=2)
def batch_job_panel(job_id: str) -> None:
    with BATCH_JOBS_LOCK:
        job = dict(BATCH_JOBS.get(job_id, {}))
    if not job:
        st.warning("Batch job state is unavailable. The app may have restarted.")
        return

    terminal_refresh_key = f"batch_terminal_refresh_{job_id}"
    if job.get("status") in {"complete", "completed_with_errors", "failed"} and not st.session_state.get(terminal_refresh_key):
        st.session_state[terminal_refresh_key] = True
        st.rerun(scope="app")

    status = job.get("status")
    total_files = max(1, int(job.get("files_total", 0)))
    files_done = int(job.get("files_done", 0))
    progress = files_done / total_files
    if status == "running":
        if job.get("stage") == "ocr" and job.get("current_regions"):
            fraction = job["current_regions_done"] / max(1, job["current_regions"])
            progress = (files_done + 0.2 + 0.8 * fraction) / total_files
        elif job.get("stage") == "layout":
            progress = (files_done + 0.1) / total_files
        progress = min(0.99, max(0.0, progress))
        st.progress(progress, text=job.get("message", "Processing batch"))
        st.caption(
            f"Files {files_done}/{job['files_total']} · OCR regions "
            f"{job['regions_done']}/{job['regions_total']} · failed regions {job['failed_regions']}"
        )
        avg_call = job.get("avg_api_call_seconds")
        eta = job.get("eta_seconds")
        if eta is not None:
            finish = datetime.now().astimezone() + timedelta(seconds=eta)
            timing = f"Estimated finish {finish.strftime('%H:%M:%S')} (about {_format_duration(eta)} left)"
            if avg_call is not None:
                timing += f" · avg API call {avg_call:.1f}s"
            st.caption(timing)
        else:
            st.caption("ETA will appear after layout and OCR timings are available.")
    elif status in {"complete", "completed_with_errors"}:
        if status == "complete":
            st.success(f"Batch ready: {job['successful_files']} files, {job['successful_regions']} OCR regions.")
        else:
            st.warning(
                f"Batch finished with issues: {job['successful_files']} files exported, "
                f"{job['failed_files']} files skipped, {job['failed_regions']} regions exhausted all keys."
            )
        if job.get("export_zip"):
            st.download_button(
                "Download one JSON per page (ZIP)",
                job["export_zip"],
                job.get("export_zip_name", "batch_annotations.zip"),
                "application/zip",
                key=f"download_batch_zip_{job_id}",
                help="The archive contains one task JSON per processed page and a manifest for every uploaded file.",
            )
        if job.get("export_json"):
            st.download_button(
                "Download combined JSON (compatibility)",
                job["export_json"],
                "batch_annotations.json",
                "application/json",
                key=f"download_batch_{job_id}",
            )
        for issue in job.get("region_failures", [])[:5]:
            st.caption(f"{issue['file']} · region {issue['region']}: {issue['error']}")
        for issue in job.get("file_errors", [])[:5]:
            st.caption(f"{issue['file']}: {issue['error']}")
        for issue in job.get("file_warnings", [])[:5]:
            st.caption(f"{issue['file']}: {'; '.join(issue['warnings'])}")
    elif status == "failed":
        st.error(job.get("message", "Batch processing failed."))
    else:
        st.info(job.get("message", "Batch is queued."))


def b64_jpeg(image: Image.Image, quality: int = 82) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def scan_html(image: Image.Image, caption: str) -> str:
    return f"""
    <div class="scan-wrap">
      <img src="data:image/jpeg;base64,{b64_jpeg(image)}" class="scan-img"/>
      <div class="scan-grid"></div>
      <div class="scan-beam"></div>
      <div class="scan-corner tl"></div><div class="scan-corner tr"></div>
      <div class="scan-corner bl"></div><div class="scan-corner br"></div>
      <div class="scan-label">{escape(caption)}</div>
    </div>"""


def feed_html(dets: list[dict], shown: int, lang: str) -> str:
    rows = []
    for i, d in list(enumerate(dets[:shown], 1))[-9:][::-1]:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        rows.append(
            f'<div class="feed-row" style="--c:{color_of(d)}"><span class="dot"></span>'
            f'<b>{escape(display_label(lang, d["label"]))}</b><span class="conf">{d["conf"] * 100:.0f}%</span>'
            f'<span class="xy">#{i} Â· [{x1},{y1},{x2},{y2}]</span></div>')
    return '<div class="feed">' + "".join(rows) + "</div>"


def stats_html(shown: int, total: int, dets: list[dict], elapsed: float, device: str) -> str:
    seen = dets[:shown]
    avg = sum(d["conf"] for d in seen) / len(seen) * 100 if seen else 0
    kinds = len({d["label"] for d in seen})
    tiles = [("Regions", f"{shown}/{total}"), ("Classes", str(kinds)), ("Avg conf", f"{avg:.0f}%"),
             ("Inference", f"{elapsed * 1000:.0f} ms"), ("Device", device.upper())]
    return '<div class="tiles">' + "".join(f'<div class="tile"><span>{k}</span><b>{v}</b></div>' for k, v in tiles) + "</div>"


def chips_html(dets: list[dict], shown: int, lang: str) -> str:
    counts = collections.Counter(d["label"] for d in dets[:shown])
    return '<div class="chips">' + "".join(
        f'<span class="chip" style="--c:{color_of(lbl)}">{escape(display_label(lang, lbl))} <i>{n}</i></span>'
        for lbl, n in counts.most_common()) + "</div>"


def legend_html(lang: str, present: set[str] | None = None) -> str:
    out = []
    for group, members in GROUPS:
        names = [n for n in members if present is None or n in present]
        if not names:
            continue
        chips = "".join(f'<span class="chip" style="--c:{members[n]}">{escape(display_label(lang, n))}</span>' for n in names)
        out.append(f'<div class="legend-group"><span class="legend-title">{group}</span>{chips}</div>')
    return '<div class="legend">' + "".join(out) + "</div>"


def progress_html(p: float, text: str) -> str:
    return (f'<div class="pbar"><div class="pfill" style="width:{p * 100:.0f}%"></div>'
            f'<span>{escape(text)}</span></div>')


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap');
:root{--indic:'Nirmala UI','Noto Sans','Noto Sans Devanagari','Noto Sans Bengali','Noto Sans Tamil','Noto Sans Telugu',
 'Noto Sans Kannada','Noto Sans Malayalam','Noto Sans Gujarati','Noto Sans Gurmukhi','Noto Sans Oriya','Segoe UI',sans-serif}
.stApp{background:radial-gradient(1200px 600px at 10% -10%,#1b1f4a 0%,transparent 60%),
 radial-gradient(900px 500px at 100% 0%,#3a1450 0%,transparent 55%),#0a0b1a;}
.hero{padding:1.2rem 0 .4rem;animation:rise .8s ease both}
.hero h1{font-family:'Space Grotesk',sans-serif;font-size:3rem;margin:0;line-height:1.1;
 background:linear-gradient(90deg,#7cf3ff,#a78bfa,#ff7ad9,#7cf3ff);background-size:300% 100%;
 -webkit-background-clip:text;background-clip:text;color:transparent;animation:flow 6s linear infinite}
.hero p{color:#9aa0c3;margin:.4rem 0 0;font-size:1.05rem}
@keyframes flow{to{background-position:300% 0}}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes pop{from{opacity:0;transform:translateX(-12px) scale(.97)}to{opacity:1;transform:none}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(124,243,255,.45)}50%{box-shadow:0 0 0 10px rgba(124,243,255,0)}}
@keyframes reveal{from{opacity:0}to{opacity:1}}
.model-card{border:1px solid #2a2f5a;border-radius:16px;padding:.9rem 1.1rem;margin:.2rem 0 .6rem;
 background:linear-gradient(135deg,rgba(30,34,80,.7),rgba(20,22,50,.7));animation:rise .6s ease both}
.model-card h3{margin:0;font-family:'Space Grotesk',sans-serif;color:#eef;display:flex;align-items:center;gap:.5rem}
.model-card .badge{margin-left:auto;font-size:.8rem;padding:.15rem .6rem;border-radius:99px;
 background:#16315a;color:#7cf3ff;border:1px solid #2b5c9a}
.model-card.live{animation:pulse 1.6s infinite}
.model-card p{margin:.3rem 0 0;color:#9aa0c3;font-size:.9rem}
.scan-wrap{position:relative;max-width:900px;margin:auto;border-radius:14px;overflow:hidden;
 border:1px solid #3b82f6;box-shadow:0 0 40px rgba(59,130,246,.35)}
.scan-img{display:block;width:100%;filter:brightness(.8) contrast(1.05)}
.scan-grid{position:absolute;inset:0;background-image:linear-gradient(rgba(124,243,255,.12) 1px,transparent 1px),
 linear-gradient(90deg,rgba(124,243,255,.12) 1px,transparent 1px);background-size:34px 34px;animation:gridfade 1.2s ease-in-out infinite alternate}
@keyframes gridfade{from{opacity:.25}to{opacity:.9}}
.scan-beam{position:absolute;left:0;right:0;height:90px;top:-90px;
 background:linear-gradient(180deg,transparent,rgba(124,243,255,.55) 85%,#e8fdff 100%);
 border-bottom:2px solid #e8fdff;box-shadow:0 6px 30px 6px rgba(124,243,255,.7);animation:sweep 1.5s ease-in-out infinite}
@keyframes sweep{0%{top:-90px}100%{top:100%}}
.scan-corner{position:absolute;width:30px;height:30px;border:3px solid #7cf3ff}
.tl{top:10px;left:10px;border-right:0;border-bottom:0}.tr{top:10px;right:10px;border-left:0;border-bottom:0}
.bl{bottom:10px;left:10px;border-right:0;border-top:0}.br{bottom:10px;right:10px;border-left:0;border-top:0}
.scan-label{position:absolute;bottom:14px;left:50%;transform:translateX(-50%);padding:.25rem .9rem;border-radius:99px;
 background:rgba(8,10,30,.8);color:#7cf3ff;font-family:'Space Grotesk',sans-serif;letter-spacing:.12em;font-size:.8rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:.5rem;margin-bottom:.6rem}
.tile{background:#12153a;border:1px solid #262b5e;border-radius:12px;padding:.5rem .7rem;animation:rise .4s ease both}
.tile span{display:block;color:#8a90b8;font-size:.7rem;text-transform:uppercase;letter-spacing:.08em}
.tile b{color:#fff;font-size:1.2rem;font-family:'Space Grotesk',sans-serif}
.feed{display:flex;flex-direction:column;gap:.35rem;min-height:300px;font-family:var(--indic)}
.feed-row{display:flex;align-items:center;gap:.5rem;padding:.4rem .7rem;border-radius:10px;border-left:4px solid var(--c);
 background:rgba(255,255,255,.04);animation:pop .35s ease both;color:#e8eaff;font-size:.9rem}
.feed-row .dot{width:9px;height:9px;border-radius:50%;background:var(--c);box-shadow:0 0 10px var(--c)}
.feed-row .conf{margin-left:auto;color:var(--c);font-weight:700}
.feed-row .xy{color:#7d83ab;font-size:.72rem}
.chips{display:flex;flex-wrap:wrap;gap:.35rem;margin:.5rem 0;font-family:var(--indic)}
.chip{padding:.15rem .6rem;border-radius:99px;border:1px solid var(--c);color:var(--c);font-size:.8rem;animation:pop .3s ease both}
.chip i{font-style:normal;background:var(--c);color:#0a0b1a;border-radius:99px;padding:0 .4rem;margin-left:.2rem;font-weight:700}
.legend{display:flex;flex-direction:column;gap:.4rem;margin:.6rem 0;font-family:var(--indic)}
.legend-group{display:flex;flex-wrap:wrap;gap:.35rem;align-items:center}
.legend-title{min-width:120px;color:#8a90b8;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;font-family:'Space Grotesk',sans-serif}
.pbar{position:relative;height:26px;border-radius:99px;background:#12153a;border:1px solid #262b5e;overflow:hidden;margin:.3rem 0 .6rem}
.pfill{height:100%;background:linear-gradient(90deg,#3b82f6,#a78bfa,#ff7ad9);transition:width .2s;
 background-size:100% 100%}
.pbar span{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:.78rem;color:#fff;font-family:var(--indic)}
</style>
"""


def list_examples() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for d in EXAMPLE_DIRS:
        if d.exists():
            for p in sorted([*d.glob("*.png"), *d.glob("*.jpg")]):
                out[p.stem] = p
    return out


def download_weights(spec: ModelSpec) -> None:
    WEIGHTS.mkdir(exist_ok=True)
    dest = WEIGHTS / spec.file
    tmp = dest.with_suffix(dest.suffix + ".part")
    bar = st.progress(0.0, text=f"Downloading {spec.file}â€¦")
    with urllib.request.urlopen(ZENODO.format(spec.file)) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) or 1
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            bar.progress(min(done / total, 1.0), text=f"Downloading {spec.file} Â· {done / 1e6:.0f}/{total / 1e6:.0f} MB")
    tmp.replace(dest)
    bar.empty()


def reset_defaults() -> None:
    st.session_state.update(DEFAULTS)
    for k in ("result", "sig"):
        st.session_state.pop(k, None)


def sidebar() -> dict:
    with st.sidebar:
        st.markdown("### Control room")
        just_downloaded = st.session_state.pop("_enable_after_download", None)
        if just_downloaded:
            st.session_state[f"use_{just_downloaded}"] = True
        chosen: list[str] = []
        for key, spec in MODELS.items():
            ok, why = model_status(spec)
            label = f"{spec.title}  Â·  mAP {spec.map}"
            on = st.toggle(label, value=ok, key=f"use_{key}", disabled=not ok, help=why or spec.blurb)
            if on and ok:
                chosen.append(key)
            if not ok:
                if st.button(f"Download {spec.title} weights", key=f"dl_{key}"):
                    download_weights(spec)
                    st.session_state["_enable_after_download"] = key  # applied before the toggle is drawn on the rerun
                    st.rerun()
        st.divider()
        st.markdown("##### Region names")
        st.selectbox("Language", list(LANGS), format_func=lambda k: LANGS[k], key="lang",
                     help="Class names in the feed, chips, legend, tables and the final annotated page.")
        st.markdown("##### Gemini OCR")
        st.selectbox("OCR model", list(GEMINI_OCR_MODELS), key="gemini_model",
                     help="Choose the model before running OCR. Failed regions are retried with the other configured API keys.")
        st.divider()
        st.markdown("##### Accuracy")
        boost = st.toggle("Multi-scale boost", key="boost",
                          help="Runs every model at two image sizes and fuses the boxes, recovering small or faint regions.")
        fuse_on = st.toggle("Ensemble fusion", key="fuse",
                            help="Merges the boxes of all enabled models into one more complete result.")
        conf = st.slider("Confidence threshold", 0.05, 0.95, step=0.05, key="conf",
                         help="Higher values keep fewer low-confidence regions; default is 0.35.")
        iou = st.slider("NMS IoU", 0.1, 0.95, step=0.05, key="iou")
        imgsz = st.select_slider("Inference size", [640, 800, 1024, 1280], key="imgsz")
        speed = st.select_slider("Reveal speed", ["Cinematic", "Normal", "Fast", "Instant"], key="speed")
        st.divider()
        st.caption(f"Device: **{device_name().upper()}**")
        st.button("Reset to defaults", width="stretch", on_click=reset_defaults)
    return dict(models=chosen, conf=conf, iou=iou, imgsz=imgsz, speed=speed, boost=boost, fuse=fuse_on)


def step_delay(speed: str, n: int) -> float:
    total = {"Cinematic": 6.0, "Normal": 3.0, "Fast": 1.2, "Instant": 0.0}[speed]
    return min(total / max(n, 1), 0.6)


def reveal(spec: ModelSpec, compute, shown_img: Image.Image, scale: float, cfg: dict, lang: str, device: str) -> dict | None:
    """One model's animated panel: show scan, run `compute`, then draw its boxes one by one."""
    card = st.empty()
    card.html(f'<div class="model-card live"><h3>{spec.title}<span class="badge">loadingâ€¦</span></h3>'
              f'<p>{spec.blurb}</p></div>')
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        canvas_ph = st.empty()
        canvas_ph.html(scan_html(shown_img, f"{spec.title.upper()} Â· ANALYSING"))
    with right:
        stats_ph, prog_ph, chips_ph, feed_ph = st.empty(), st.empty(), st.empty(), st.empty()

    try:
        dets, elapsed = compute()
    except Exception as exc:  # keep the app alive if one model fails
        canvas_ph.empty()
        card.html(f'<div class="model-card"><h3>{spec.title}<span class="badge">failed</span></h3></div>')
        right.error(f"{spec.title} failed: {exc}")
        return None

    card.html(f'<div class="model-card live"><h3>{spec.title}<span class="badge">detecting</span></h3>'
              f'<p>{spec.blurb}</p></div>')
    canvas = shown_img.copy()
    delay = step_delay(cfg["speed"], len(dets))
    canvas_ph.image(canvas, width="stretch", output_format="JPEG")
    for i, det in enumerate(dets, 1):
        canvas = draw_box(canvas, det, scale, i)
        canvas_ph.image(canvas, width="stretch", output_format="JPEG")
        stats_ph.html(stats_html(i, len(dets), dets, elapsed, device))
        prog_ph.html(progress_html(i / len(dets), f"Region {i} of {len(dets)}: {display_label(lang, det['label'])}"))
        chips_ph.html(chips_html(dets, i, lang))
        feed_ph.html(feed_html(dets, i, lang))
        if delay:
            time.sleep(delay)
    if not dets:
        stats_ph.html(stats_html(0, 0, dets, elapsed, device))
        right.info("No regions above the confidence threshold. Try lowering it.")
    else:
        prog_ph.html(progress_html(1.0, "Complete "))
    card.html(f'<div class="model-card"><h3>{spec.title}<span class="badge">done Â· {len(dets)} regions</span></h3>'
              f'<p>{spec.blurb}</p></div>')
    st.divider()
    return dict(dets=dets, elapsed=elapsed)


def analyse(image: Image.Image, cfg: dict, lang: str) -> None:
    device = device_name()
    shown_img, scale = fit(image)

    stage = st.empty()
    stage.html(scan_html(shown_img, "SCANNING DOCUMENT"))
    time.sleep(1.8)
    stage.empty()

    results: dict[str, dict] = {}
    for key in cfg["models"]:
        r = reveal(MODELS[key], lambda k=key: run_model(k, image, cfg, device), shown_img, scale, cfg, lang, device)
        if r:
            results[key] = r

    if cfg["fuse"] and len(results) >= 2:
        def fused():
            t0 = time.perf_counter()
            dets = fuse([r["dets"] for r in results.values()], image.size, cfg["conf"], 0.55)
            dets = prune_redundant_detections(dets)
            return dets, sum(r["elapsed"] for r in results.values()) + time.perf_counter() - t0
        r = reveal(FUSION, fused, shown_img, scale, cfg, lang, device)
        if r:
            results["fusion"] = r

    st.session_state["result"] = results
    st.session_state["shown_img"] = image.copy()  # original full-resolution page for exports and crop previews
    st.session_state["result_id"] = uuid.uuid4().hex


def title_of(key: str) -> str:
    return FUSION.title if key == "fusion" else MODELS[key].title


@st.dialog("Detection crop", dismissible=False)
def show_detection_crop(model_title: str, number: int, detection: dict, bounds, crop: Image.Image | None,
                        upscaled: Image.Image | None, upscale_error: str | None,
                        ocr_text_prefix: str, result_id: str, model_key: str, detection_index: int) -> None:
    if bounds is None or crop is None:
        st.info("The selected detection has an invalid or empty box.")
        if st.button("Close", key=f"close_invalid_{ocr_text_prefix}"):
            st.session_state["active_crop_dialog"] = None
            st.rerun()
        return
    x1, y1, x2, y2 = bounds
    st.caption(
        f"{model_title} | Detection #{number} | {detection['label']} | confidence {detection['conf']:.3f} | "
        f"[{x1}, {y1}, {x2}, {y2}] px"
    )
    original_col, upscaled_col = st.columns(2)
    original_col.image(crop, caption="Original crop", width="stretch")
    upscale_key = f"crop_upscale_{ocr_text_prefix}"
    upscale_error_key = f"crop_upscale_error_{ocr_text_prefix}"
    upscaled = st.session_state.get(upscale_key, upscaled)
    if upscaled is None and upscaled_col.button("Upscale crop with ESPCN x2", key=upscale_key + "_button"):
        try:
            with st.spinner("Upscaling crop"):
                upscaled = upscale_espcn(crop.tobytes(), crop.width, crop.height)
            st.session_state[upscale_key] = upscaled
            st.session_state.pop(upscale_error_key, None)
        except Exception as exc:
            st.session_state[upscale_error_key] = str(exc)
        st.rerun()
    if upscaled is not None:
        upscaled_col.image(
            upscaled,
            caption=f"ESPCN x2 | {upscaled.width} x {upscaled.height} px",
            width="stretch",
        )
    elif upscale_error := st.session_state.get(upscale_error_key):
        upscaled_col.warning(f"Could not upscale this crop: {upscale_error}")
    st.markdown("#### Gemini OCR")
    record_key = region_record_key(result_id, model_key, detection_index)
    ocr_text_key = f"ocr_text_{record_key}"
    records = st.session_state.setdefault("region_records", {})
    if detection["label"] in NON_TEXT_CLASSES:
        st.caption("OCR is skipped for image regions, including regions detected as advertisements.")
    else:
        selected_gemini_model = GEMINI_OCR_MODELS[st.session_state["gemini_model"]]
        record = records.get(record_key)
        if record is None or record.get("ocr", {}).get("status") != "complete":
            if record and record.get("ocr", {}).get("status") == "error":
                st.caption("All configured keys failed on the last attempt. Retry after checking the key or network status.")
            else:
                st.caption(f"Selected model: {selected_gemini_model}. Run OCR when ready.")
            if st.button("Run Gemini OCR", key=f"run_ocr_{record_key}", type="primary"):
                with st.spinner(f"Waiting for {selected_gemini_model}"):
                    record = ensure_region_ocr(
                        result_id, model_key, detection_index, detection, bounds, crop, selected_gemini_model
                    )
                if record["ocr"].get("status") == "complete" and not st.session_state.get(ocr_text_key):
                    st.session_state[ocr_text_key] = record["ocr"].get("text", "")
        if record is not None:
            if record["ocr"]["status"] == "error":
                st.error(record["ocr"]["error"])
            elif record["ocr"].get("model") != selected_gemini_model:
                st.info(f"This region was already processed with {record['ocr'].get('model')}; it will not be sent again.")
            st.session_state.setdefault(ocr_text_key, record["ocr"].get("text", ""))
            st.text_area("OCR transcription (editable)", key=ocr_text_key, height=180)
            record["ocr"]["text"] = st.session_state[ocr_text_key]
            st.caption(f"Model used: {record['ocr'].get('model')}. If its assigned key fails, the region is retried with the other configured keys.")
    if st.button("Close", key=f"close_{ocr_text_prefix}"):
        st.session_state["active_crop_dialog"] = None
        st.rerun()


def summary(image_name: str, lang: str, task_id: int = 1, source_filename: str | None = None) -> None:
    results = st.session_state.get("result")
    page = st.session_state.get("shown_img")
    if not results or page is None:
        return

    st.markdown("## Results")
    rows = []
    for key, result in results.items():
        detections = result["dets"]
        rows.append({
            "Model": title_of(key),
            "Regions": len(detections),
            "Classes": len({d["label"] for d in detections}),
            "Avg confidence": round(sum(d["conf"] for d in detections) / len(detections), 3) if detections else 0.0,
            "Time (ms)": round(result["elapsed"] * 1000),
        })
    st.dataframe(rows, width="stretch", hide_index=True)

    counts: dict[str, dict[str, int]] = {}
    for key, result in results.items():
        for label, count in collections.Counter(d["label"] for d in result["dets"]).items():
            counts.setdefault(display_label(lang, label), {})[title_of(key)] = count
    if counts:
        st.caption("Regions per class")
        st.bar_chart(counts, horizontal=True, height=max(240, 28 * len(counts)))

    keys = list(results)
    result_id = st.session_state.get("result_id", "")
    st.markdown("### Gemini transcription")
    configured_keys = len(gemini_api_keys())
    st.caption(f"Selected model: {GEMINI_OCR_MODELS[st.session_state['gemini_model']]}. Regions are assigned round-robin across {configured_keys} configured API keys, with failover on errors; image regions are skipped.")
    if st.button("Transcribe All", key=f"transcribe_all_{result_id}", type="primary"):
        if not configured_keys:
            st.error("No Gemini API keys found. Check numbered key entries in .env.")
        else:
            eligible = []
            for model_key, result in results.items():
                for index, detection in enumerate(result["dets"]):
                    if detection["label"] == "image":
                        continue
                    bounds = crop_bounds(page, detection["box"])
                    crop = page.crop(bounds) if bounds else None
                    if bounds is not None and crop is not None:
                        eligible.append((model_key, index, detection, bounds, crop))
            progress = st.progress(0, text=f"Sending regions across {configured_keys} keys")
            complete, failed, skipped = asyncio.run(transcribe_regions_async(
                result_id, eligible, GEMINI_OCR_MODELS[st.session_state["gemini_model"]], progress
            ))
            progress.empty()
            st.success(f"OCR batch complete: {complete} newly transcribed, {failed} errors, {skipped} already processed.")

    tabs = st.tabs([title_of(key) for key in keys])
    context = (st.session_state.get("sig"), result_id)
    context_key = hashlib.sha1(repr(context).encode("utf-8")).hexdigest()[:12]
    click_events = st.session_state.setdefault("annotation_click_ids", {})
    page_image_b64 = b64_jpeg(page, 85)
    st.caption("Click a text region to run Gemini OCR and review its transcription. Image regions, including advertisements, are skipped.")

    for tab, key in zip(tabs, keys):
        result = results[key]
        detections = result["dets"]
        with tab:
            component_detections = [
                {
                    "box": [float(value) for value in detection["box"]],
                    "label": detection["label"],
                    "name": display_label(lang, detection["label"]),
                    "conf": float(detection["conf"]),
                    "color": color_of(detection),
                    "transcribed": bool(
                        (record := st.session_state.get("region_records", {}).get(
                            region_record_key(result_id, key, index)
                        )) and record.get("ocr", {}).get("status") == "complete"
                    ),
                }
                for index, detection in enumerate(detections)
            ]
            component_key = f"annotations_{context_key}_{key}"
            click = annotation_view(
                image_b64=page_image_b64,
                image_width=page.width,
                image_height=page.height,
                detections=component_detections,
                key=component_key,
                default=None,
            )
            st.html(legend_html(lang, {d["label"] for d in detections}))

            if isinstance(click, dict) and click.get("nonce") != click_events.get(component_key):
                index = click.get("index")
                if isinstance(index, int) and 0 <= index < len(detections):
                    click_events[component_key] = click["nonce"]
                    detection = detections[index]
                    bounds = crop_bounds(page, detection["box"])
                    crop = page.crop(bounds) if bounds else None
                    ocr_text_prefix = f"{context_key}_{key}_{index}"
                    st.session_state["active_crop_dialog"] = {
                        "model_title": title_of(key),
                        "number": index + 1,
                        "detection": detection,
                        "bounds": bounds,
                        "crop": crop,
                        "upscaled": None,
                        "upscale_error": None,
                        "ocr_text_prefix": ocr_text_prefix,
                        "result_id": result_id,
                        "model_key": key,
                        "detection_index": index,
                    }

            buffer = io.BytesIO()
            annotate_png(page, detections).save(buffer, "PNG")
            st.download_button(
                "Annotated image (PNG)", buffer.getvalue(), f"{image_name}_{key}.png", "image/png",
                key=f"dp_{key}",
            )

    active_dialog = st.session_state.get("active_crop_dialog")
    if active_dialog:
        show_detection_crop(**active_dialog)

    st.markdown("### Full page cutout data")
    st.caption("Exports the selected/fused layout in the same task JSON schema as the project examples.")
    if st.button("Prepare full JSON export", key="prepare_full_json"):
        export_model_key = "fusion" if "fusion" in results else keys[0]
        detections = results[export_model_key]["dets"]
        eligible = []
        for index, detection in enumerate(detections):
            if detection["label"] == "image":
                continue
            bounds = crop_bounds(page, detection["box"])
            crop = page.crop(bounds) if bounds else None
            if bounds is not None and crop is not None:
                eligible.append((export_model_key, index, detection, bounds, crop))
        progress = st.progress(0, text="Preparing task JSON")
        if eligible:
            asyncio.run(transcribe_regions_async(
                result_id, eligible, GEMINI_OCR_MODELS[st.session_state["gemini_model"]], progress
            ))
        records = st.session_state.setdefault("region_records", {})
        ocr_texts = {
            index: (records.get(region_record_key(result_id, export_model_key, index), {})
                    .get("ocr", {}).get("text", "") or "")
            for index in range(len(detections))
        }
        task_export = build_task_export(task_id, image_name, source_filename, page, detections, ocr_texts)
        st.session_state["prepared_full_json"] = json.dumps(task_export, indent=2, ensure_ascii=False)
        progress.empty()
    if st.session_state.get("prepared_full_json"):
        st.download_button("Download full JSON", st.session_state["prepared_full_json"],
                           f"{image_name}.json", "application/json", key="download_full_json")


def file_manager_panel(cfg: dict) -> tuple[bytes | None, str | None]:
    """Keep uploaded pages and their completion flags in this Streamlit session."""
    st.html("""<style>
      .st-key-file_manager_list { position: sticky; top: .75rem; z-index: 5;
        border: 1px solid rgba(124, 58, 237, .35); border-radius: 14px;
        background: color-mix(in srgb, var(--secondary-background-color) 94%, #7c3aed 6%);
        box-shadow: 0 8px 24px rgba(30, 20, 70, .18); }
      .st-key-file_manager_list [data-testid="stMarkdownContainer"] { font-size: .78rem; line-height: 1.2; }
      .st-key-file_manager_list [data-testid="stButton"] button,
      .st-key-file_manager_list [data-testid="stCheckbox"] label { font-size: .72rem; }
    </style>""")
    st.markdown("### File manager")
    st.caption("Add batches; open a page to work on it.")
    uploads = st.file_uploader(
        "Add image files", type=["png", "jpg", "jpeg", "bmp", "webp"],
        accept_multiple_files=True, key="file_manager_uploads", label_visibility="collapsed",
    )
    items = st.session_state.setdefault("file_manager_items", [])
    known_ids = {item["id"] for item in items}
    processed_uploads = st.session_state.setdefault("processed_upload_file_ids", set())
    added_ids = []
    for uploaded in uploads or []:
        upload_token = getattr(uploaded, "file_id", None)
        if upload_token and upload_token in processed_uploads:
            continue
        data = uploaded.getvalue()
        digest = hashlib.sha256(uploaded.name.encode("utf-8") + b"\0" + data).hexdigest()[:16]
        if digest not in known_ids:
            thumbnail_data = None
            try:
                with Image.open(io.BytesIO(data)) as im:
                    thumb = im.convert("RGB")
                    thumb.thumbnail((64, 64))
                    thumb_buffer = io.BytesIO()
                    thumb.save(thumb_buffer, format="JPEG", quality=75)
                    thumbnail_data = thumb_buffer.getvalue()
            except Exception:
                pass
            items.append({"id": digest, "name": uploaded.name, "data": data, "thumbnail": thumbnail_data})
            known_ids.add(digest)
            added_ids.append(digest)
        if upload_token:
            processed_uploads.add(upload_token)
    if added_ids and not st.session_state.get("selected_manager_file_id"):
        st.session_state["selected_manager_file_id"] = added_ids[0]

    if not items:
        st.info("No files uploaded yet.")
        return None, None

    selected_id = st.session_state.get("selected_manager_file_id")
    if selected_id not in known_ids:
        selected_id = items[0]["id"]
        st.session_state["selected_manager_file_id"] = selected_id

    with st.container(height=620, border=True, key="file_manager_list"):
        for index, item in enumerate(items, 1):
            thumb_col, name_col, done_col = st.columns([0.8, 2.4, 0.8], vertical_alignment="center")
            if item.get("thumbnail"):
                thumb_col.image(Image.open(io.BytesIO(item["thumbnail"])), width=54)
            else:
                thumb_col.caption("No preview")
            name_col.markdown(f"**{index}. {escape(item['name'])}**")
            if name_col.button("Open", key=f"open_file_{item['id']}", width="stretch"):
                st.session_state["selected_manager_file_id"] = item["id"]
                selected_id = item["id"]
            done_key = f"file_done_{item['id']}"
            st.session_state.setdefault(done_key, False)
            done_col.checkbox("Done", key=done_key, label_visibility="collapsed", help="Mark this page finished")

    st.markdown("#### Batch export")
    st.caption("Detect each uploaded page, transcribe its text regions, and export the pages as one JSON array.")
    keys = gemini_api_keys()
    current_job_id = st.session_state.get("batch_job_id")
    with BATCH_JOBS_LOCK:
        current_job = dict(BATCH_JOBS.get(current_job_id, {})) if current_job_id else {}
    batch_running = current_job.get("status") in {"queued", "running"}
    if not cfg.get("models"):
        st.caption("Enable at least one available layout model in the sidebar first.")
    elif not keys:
        st.caption("Configure at least one Gemini API key before starting batch OCR.")
    if st.button(
        "Process all files and export JSON",
        key="process_all_files_batch",
        type="primary",
        width="stretch",
        disabled=batch_running or not items or not cfg.get("models") or not keys,
    ):
        batch_files = [{"id": item["id"], "name": item["name"], "data": item["data"]} for item in items]
        job_id = start_batch_job(
            batch_files,
            cfg,
            GEMINI_OCR_MODELS[st.session_state["gemini_model"]],
        )
        st.session_state["batch_job_id"] = job_id
        current_job_id = job_id

    if current_job_id:
        batch_job_panel(current_job_id)

    selected = next((item for item in items if item["id"] == selected_id), None)
    if selected is None:
        return None, None
    return selected["data"], selected["name"]


def activate_file_workspace(file_id: str | None) -> None:
    """Keep each uploaded page's detections and OCR in this session when switching pages."""
    active_id = st.session_state.get("active_manager_file_id")
    if active_id == file_id:
        return

    workspaces = st.session_state.setdefault("file_manager_workspaces", {})
    if active_id and st.session_state.get("sig", (None,))[0] == "File manager":
        workspaces[active_id] = {
            key: st.session_state[key]
            for key in ("sig", "result", "shown_img", "result_id", "region_records", "annotation_click_ids")
            if key in st.session_state
        }

    for key in ("sig", "result", "shown_img", "result_id", "region_records", "annotation_click_ids",
                "prepared_full_json", "active_crop_dialog"):
        st.session_state.pop(key, None)

    if file_id and file_id in workspaces:
        st.session_state.update(workspaces[file_id])
    st.session_state["active_manager_file_id"] = file_id


def main() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    # Migrate stale selector values once; preserve the user's choice on reruns.
    if st.session_state.get("gemini_model") not in GEMINI_OCR_MODELS:
        st.session_state["gemini_model"] = DEFAULTS["gemini_model"]
    st.html(CSS)
    if "gemini_key_preflight" not in st.session_state:
        with st.spinner("Checking configured Gemini API keys"):
            st.session_state["gemini_key_preflight"] = check_gemini_keys()
    preflight = st.session_state["gemini_key_preflight"]
    if preflight and any(row.get("status") != "available" for row in preflight):
        with st.expander("Gemini API key event log", expanded=True):
            st.dataframe(preflight, hide_index=True, width="stretch")
    elif preflight:
        with st.expander("Gemini API key event log"):
            st.dataframe(preflight, hide_index=True, width="stretch")
    st.html('<div class="hero"><h1>IndicDLP Live Layout Studio</h1>'
            '<p>Upload pages in the file manager, then analyse each page with layout detection and OCR.</p></div>')
    cfg = sidebar()
    lang = st.session_state["lang"]

    workspace_col, manager_col = st.columns([3.5, 1.2], gap="large")
    with manager_col:
        selected_file_data, selected_file_name = file_manager_panel(cfg)

    with workspace_col:
        examples = list_examples()
        src = st.radio("Source", ["File manager", "Sample gallery"], horizontal=True,
                       label_visibility="collapsed")
        manager_file_id = st.session_state.get("selected_manager_file_id") if src == "File manager" else None
        activate_file_workspace(manager_file_id)
        image: Image.Image | None = None
        name = "document"
        if src == "File manager":
            if selected_file_data is not None:
                try:
                    image = Image.open(io.BytesIO(selected_file_data)).convert("RGB")
                    name = Path(selected_file_name or "document").stem
                except Exception:
                    st.error("That file couldn't be read as an image.")
            else:
                st.info("Upload one or more pages in the File manager on the right.")
        elif examples:
            pick = st.selectbox("Sample page", list(examples), index=0)
            image = Image.open(examples[pick]).convert("RGB")
            name = pick
        else:
            st.warning("No sample images found.")

        if image is None:
            return
        if not cfg["models"]:
            st.warning("Enable at least one model in the sidebar.")
            return

        preview, _ = fit(image, 700)
        c1, c2 = st.columns([1, 1.2], gap="large")
        c1.image(preview, caption=f"{name} - {image.width}x{image.height}px", width="stretch")
        with c2:
            st.markdown("#### Ready to analyse")
            st.write(f"**Models:** {', '.join(MODELS[k].title for k in cfg['models'])}"
                     + (" + Ensemble Fusion" if cfg["fuse"] and len(cfg["models"]) > 1 else ""))
            st.write(f"**Confidence:** {cfg['conf']:.2f} | **IoU:** {cfg['iou']:.2f} | **Size:** {cfg['imgsz']} px"
                     + (" | multi-scale" if cfg["boost"] else ""))
            go = st.button("Scan & detect", type="primary", width="stretch")

        sig = (src, name, image.size, image_fingerprint(image), tuple(cfg["models"]), cfg["conf"], cfg["iou"],
               cfg["imgsz"], cfg["boost"], cfg["fuse"])
        if st.session_state.get("sig") != sig:
            st.session_state["result"] = None
            st.session_state.pop("shown_img", None)
            st.session_state.pop("sig", None)
            st.session_state.pop("annotation_click_ids", None)
            st.session_state.pop("result_id", None)
            st.session_state.pop("active_crop_dialog", None)
            st.session_state.pop("region_records", None)
            st.session_state.pop("prepared_full_json", None)
        if go:
            st.session_state["result"] = None
            st.session_state["sig"] = sig
            st.session_state.pop("annotation_click_ids", None)
            st.session_state.pop("result_id", None)
            st.session_state.pop("active_crop_dialog", None)
            st.session_state.pop("region_records", None)
            st.session_state.pop("prepared_full_json", None)
            st.divider()
            analyse(image, cfg, lang)
        if st.session_state.get("sig") == sig:
            manager_items = st.session_state.get("file_manager_items", [])
            selected_file_id = st.session_state.get("selected_manager_file_id") if src == "File manager" else None
            task_id = next((i for i, item in enumerate(manager_items, 1) if item["id"] == selected_file_id), 1)
            summary(name, lang, task_id, selected_file_name if src == "File manager" else None)

if __name__ == "__main__":
    main()
