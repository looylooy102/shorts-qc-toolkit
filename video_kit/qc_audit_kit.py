"""qc_audit_kit — 업로드 전 자동 검수기 (2fps UI 가이드 콘택트시트 + ffprobe/ebur128 + 프레임 급변 + 선택 ASR).

한 번의 호출로 쇼츠/릴스 마스터 MP4를 다음 4가지로 검수한다.

  1) **2fps UI 안전영역 가이드 콘택트시트**
       · 유튜브 쇼츠·틱톡 UI 가림 구역(반투명 빨간 오버레이)
           - 상단 배너 0~24%   (y 0~0.24H)
           - 하단 UI 28%       (y 0.72~1.00H)  ← 채널명·제목·AI 라벨·더보기 버튼
           - 우측 UI 16%       (x 0.84~1.00W)  ← 좋아요·댓글·공유 아이콘
       · 자막 황금 밴드(노란 테두리) — 1080×1920 기준 x 60~900 · y 1230~1360
       · 컷마다 타임코드 라벨, 급변(점프/플리커/흑프레임) 배지
  2) **ffprobe 영상 스펙** — 해상도·fps·길이·프레임 수·오디오 유무
     + **ebur128 음량** — Integrated LUFS / True Peak(dBFS) / LRA → 기준(-14 LUFS, TP ≤ -1.0 dBFS) 판정
  3) **프레임 간 급변 탐지** — 씬 점프(높은 MAD), 단발 플래시/글리치, 플리커(밝기 왕복), 흑프레임 구간
  4) **선택 ASR 대본 비교** — faster-whisper 로컬 모델(기본 small·int8·ko)로 받아쓰기 후 대본과 유사도 비교

import API
    from video_kit import qc_audit_kit as qa

    report = qa.audit("upload1080.mp4", script="대본 문장…")
    print(report["pass"], report["audio"]["integrated_lufs"], report["sheet"]["path"])

CLI
    python3 -m video_kit.qc_audit_kit -i upload1080.mp4
    python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --script-file script.txt --asr-model small
    python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --no-sheet --no-asr --json
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .video_upscale_fps_kit import probe_video

__all__ = [
    "TARGET_LUFS", "TARGET_TP_DBFS", "LUFS_TOLERANCE", "UI_ZONES", "SUBTITLE_BAND_PX_1080",
    "probe_video", "measure_loudness", "detect_frame_issues", "draw_ui_guides",
    "extract_qc_sheet", "compare_asr", "audit", "demo", "main",
]

# ── 기준값 ────────────────────────────────────────────────────────────────
TARGET_LUFS = -14.0          # 유튜브 쇼츠/틱톡 기준
TARGET_TP_DBFS = -1.0        # True Peak 상한 (dBFS)
LUFS_TOLERANCE = 0.5         # -14.0 ± 0.5 LU 허용

# 정규화 좌표(x0, y0, x1, y1) — 세로 9:16 쇼츠/틱톡 UI 가림 구역
UI_ZONES: dict[str, dict[str, Any]] = {
    "top_banner": {"label": "상단 24%", "long": "상단 배너 0~24%", "rect": (0.0, 0.0, 1.0, 0.24)},
    "bottom_ui": {"label": "하단 28%", "long": "하단 UI 28% (y 72~100%)", "rect": (0.0, 0.72, 1.0, 1.0)},
    "right_ui": {"label": "우측 16%", "long": "우측 UI 16% (x 84~100%)", "rect": (0.84, 0.0, 1.0, 1.0)},
}
# 자막 황금 밴드 — 1080×1920 기준 픽셀(x0, y0, x1, y1)
SUBTITLE_BAND_PX_1080 = (60, 1230, 900, 1360)
SUBTITLE_BAND_NORM = (60 / 1080, 1230 / 1920, 900 / 1080, 1360 / 1920)

_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(_HERE, "out")
# 데모(--demo)용 샘플 클립: VIDEO_KIT_SAMPLE_DIR(또는 기본 out/) 안 첫 mp4
_SAMPLE_DIR = os.environ.get("VIDEO_KIT_SAMPLE_DIR", _OUT)

_FONT_SEARCH = {
    "black": [
        os.environ.get("VIDEO_KIT_FONT", ""),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Black.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothicExtraBold.ttf",
        os.path.expanduser("~/.fonts/NanumGothic-ExtraBold.ttf"),
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ],
    "bold": [
        os.environ.get("VIDEO_KIT_FONT", ""),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
        os.path.expanduser("~/.fonts/NanumGothic-Bold.ttf"),
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ],
    "medium": [
        os.environ.get("VIDEO_KIT_FONT", ""),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        os.path.expanduser("~/.fonts/NanumGothic-Regular.ttf"),
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ],
}


def _font(weight: str, size: int):
    from PIL import ImageFont
    for p in _FONT_SEARCH.get(weight, _FONT_SEARCH["bold"]):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise FileNotFoundError("한글 폰트를 찾지 못했습니다: " + str(_FONT_SEARCH))


def _run(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


# ── ② 음량 측정 (ebur128) ─────────────────────────────────────────────────
def measure_loudness(path: str, timeout: int = 300) -> dict:
    """ebur128 로 Integrated LUFS / True Peak / LRA 를 잰다(오디오 스트림 없으면 has_audio=False).

    비디오·오디오 파일(WAV 등) 모두 지원한다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    chk = _run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                "stream=index", "-of", "csv=p=0", path], timeout=60)
    if not (chk.stdout or "").strip():
        return {
            "has_audio": False, "integrated_lufs": None, "true_peak_dbfs": None, "lra_lu": None,
            "target_lufs": TARGET_LUFS, "target_tp_dbfs": TARGET_TP_DBFS,
            "loudness_ok": False, "true_peak_ok": False, "compliant": False,
            "note": "오디오 스트림이 없습니다.",
        }
    proc = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", path,
                 "-af", "ebur128=peak=true", "-f", "null", "-"], timeout=timeout)
    log = proc.stderr or ""
    idx = log.rfind("Summary:")
    summary = log[idx:] if idx >= 0 else log
    m_i = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", summary)
    m_lra = re.search(r"LRA:\s*(-?[\d.]+)\s*LU", summary)
    m_tp = re.search(r"Peak:\s*(-?[\d.]+)\s*dBFS", summary)
    if not m_i or not m_tp:
        raise RuntimeError(f"ebur128 측정 실패: {path}\n{log[-800:]}")
    integrated = float(m_i.group(1))
    true_peak = float(m_tp.group(1))
    lra = float(m_lra.group(1)) if m_lra else None
    loud_ok = abs(integrated - TARGET_LUFS) <= LUFS_TOLERANCE + 1e-9
    tp_ok = true_peak <= TARGET_TP_DBFS + 1e-9
    return {
        "has_audio": True,
        "integrated_lufs": integrated,
        "true_peak_dbfs": true_peak,
        "lra_lu": lra,
        "target_lufs": TARGET_LUFS,
        "target_tp_dbfs": TARGET_TP_DBFS,
        "lufs_tolerance": LUFS_TOLERANCE,
        "loudness_ok": bool(loud_ok),
        "true_peak_ok": bool(tp_ok),
        "compliant": bool(loud_ok and tp_ok),
    }


# ── ③ 프레임 간 급변 탐지 ─────────────────────────────────────────────────
def _decode_gray(path: str, probe: dict, width: int = 160, timeout: int = 900) -> Iterable[np.ndarray]:
    """영상을 width px 폭의 그레이스케일 raw 프레임으로 디코드해 순서대로 낸다."""
    w, h = int(probe["width"]), int(probe["height"])
    if w <= 0 or h <= 0:
        raise ValueError(f"해상도 정보 오류: {probe}")
    gh = max(2, int(round(h * width / w / 2.0)) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", path,
           "-vf", f"scale={width}:{gh}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    nbytes = width * gh
    deadline = time.monotonic() + float(timeout)
    assert proc.stdout is not None
    try:
        while True:
            if time.monotonic() > deadline:
                proc.kill()
                proc.wait(timeout=5)
                raise subprocess.TimeoutExpired(cmd, timeout)
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(gh, width)
    finally:
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _merge_indices(indices: Sequence[int], fps: float, max_gap: int = 1) -> list[dict]:
    """프레임 인덱스 목록을 인접 구간으로 병합 → [{start_s, end_s, frames}]."""
    out: list[dict] = []
    if not indices:
        return out
    idxs = sorted(set(int(i) for i in indices))
    start = last = idxs[0]
    cnt = 1
    for i in idxs[1:]:
        if i - last <= max_gap:
            last = i
            cnt += 1
        else:
            out.append({"start_s": round(start / fps, 3), "end_s": round((last + 1) / fps, 3),
                        "frames": cnt})
            start = last = i
            cnt = 1
    out.append({"start_s": round(start / fps, 3), "end_s": round((last + 1) / fps, 3), "frames": cnt})
    return out


def detect_frame_issues(path: str, *,
                        jump_mad: float = 32.0,
                        flash_mad: float = 16.0,
                        flicker_lum: float = 12.0,
                        black_luma: float = 10.0,
                        black_min_s: float = 0.10,
                        analysis_width: int = 160,
                        timeout: int = 900) -> dict:
    """프레임 간 급변을 탐지한다(160px 그레이스케일 전체 프레임 분석).

    · jumps        : 인접 프레임 MAD ≥ jump_mad — 컷/점프(쇼츠의 정상 하드컷도 포함되므로 정보성)
    · flickers     : 평균 밝기가 flicker_lum 이상으로 오르내림이 2프레임 이상 왕복(플리커)
    · single_frame_glitches : 프레임 i가 앞뒤와 둘 다 크게 다르지만(i-1 ↔ i+1은 비슷) 단발 이상 프레임
    · black_runs   : 평균 휘도 ≤ black_luma 구간(≥ black_min_s)
    """
    t0 = time.time()
    probe = probe_video(path)
    fps = probe["fps"] or 30.0
    means: list[float] = []
    mads: list[float] = []
    glitches: list[int] = []
    prev1: np.ndarray | None = None
    prev2: np.ndarray | None = None
    skip_mad: list[float] = []       # skip_mad[i-1] = mean|frame[i+1]-frame[i-1]| (i 중심, i>=1)

    for fr in _decode_gray(path, probe, width=analysis_width, timeout=timeout):
        m = fr.astype(np.float32)
        means.append(float(m.mean()))
        if prev1 is not None:
            mad = float(np.abs(m - prev1).mean())
            mads.append(mad)
        else:
            mads.append(0.0)
        if prev2 is not None:
            sm = float(np.abs(m - prev2).mean())
            skip_mad.append(sm)
            # 중심 프레임 i = 현재 인덱스-1
            i = len(means) - 2
            if i >= 1 and mads[i] >= flash_mad and mads[i + 1] >= flash_mad:
                if sm < 0.45 * min(mads[i], mads[i + 1]):
                    glitches.append(i)
        prev2, prev1 = prev1, m

    n = len(means)
    means_arr = np.asarray(means, dtype=np.float32)
    mads_arr = np.asarray(mads, dtype=np.float32)

    # 1) 흑프레임 구간
    black_idx = [i for i, v in enumerate(means) if v <= black_luma]
    black_runs_all = _merge_indices(black_idx, fps, max_gap=1)
    black_runs = [r for r in black_runs_all
                  if (r["end_s"] - r["start_s"]) >= black_min_s - 1e-6]

    # 2) 씬 점프 / 급변
    jumps = []
    for i in range(1, n):
        if mads_arr[i] >= jump_mad:
            jumps.append({"frame": i, "time_s": round(i / fps, 3),
                          "mad": round(float(mads_arr[i]), 2)})

    # 3) 플리커 — 밝기 변화가 임계 이상으로 연속 왕복(부호 반전)
    flick_idx: list[int] = []
    for i in range(1, n - 1):
        d1 = means_arr[i] - means_arr[i - 1]
        d2 = means_arr[i + 1] - means_arr[i]
        if abs(d1) >= flicker_lum and abs(d2) >= flicker_lum and (d1 * d2) < 0:
            flick_idx.extend([i, i + 1])
    # 단발 플래시 프레임도 밝기 왕복으로 잡히므로 flicker 에서는 제외하지 않고 함께 보고
    flickers = _merge_indices(flick_idx, fps, max_gap=1)

    # 4) 단발 이상 프레임(글리치/플래시)
    glitch_events = []
    for i in sorted(set(glitches)):
        glitch_events.append({
            "frame": i, "time_s": round(i / fps, 3),
            "mad_in": round(float(mads_arr[i]), 2),
            "mad_out": round(float(mads_arr[i + 1]) if i + 1 < n else 0.0, 2),
            "skip_mad": round(float(skip_mad[i - 1]) if 0 <= i - 1 < len(skip_mad) else 0.0, 2),
        })

    return {
        "path": os.path.abspath(path),
        "fps": round(fps, 3),
        "frames_analyzed": n,
        "method": f"grayscale {analysis_width}px 이웃 프레임 MAD + 평균 휘도",
        "thresholds": {"jump_mad": jump_mad, "flash_mad": flash_mad, "flicker_lum": flicker_lum,
                       "black_luma": black_luma, "black_min_s": black_min_s},
        "luma": {"mean_avg": round(float(means_arr.mean()), 2) if n else 0.0,
                 "mean_min": round(float(means_arr.min()), 2) if n else 0.0,
                 "mean_max": round(float(means_arr.max()), 2) if n else 0.0},
        "mad": {"median": round(float(np.median(mads_arr[1:])), 2) if n > 2 else 0.0,
                "p95": round(float(np.percentile(mads_arr[1:], 95)), 2) if n > 2 else 0.0,
                "max": round(float(mads_arr.max()), 2) if n else 0.0},
        "jumps": jumps,
        "flickers": flickers,
        "single_frame_glitches": glitch_events,
        "black_runs": black_runs,
        "summary": {
            "jump_count": len(jumps),
            "flicker_runs": len(flickers),
            "single_frame_glitches": len(glitch_events),
            "black_runs": len(black_runs),
            "black_total_s": round(sum(r["end_s"] - r["start_s"] for r in black_runs), 3),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }


# ── ① UI 가이드 오버레이 + 2fps 콘택트시트 ────────────────────────────────
def _zone_px(rect: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = rect
    return (int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h)))


def draw_ui_guides(thumb: Image.Image, *,
                   show_subtitle_band: bool = True,
                   labels: bool = True) -> Image.Image:
    """썸네일 위에 쇼츠/틱톡 UI 가림 구역(반투명 빨강)·자막 밴드(노랑) 가이드를 그린다."""
    im = thumb.convert("RGB")
    tw, th = im.size
    base = im.convert("RGBA")

    # 반투명 빨간 채움(겹치는 구역은 더 진하게)
    count = np.zeros((th, tw), dtype=np.float32)
    for z in UI_ZONES.values():
        bx0, by0, bx1, by1 = _zone_px(z["rect"], tw, th)
        count[by0:by1, bx0:bx1] += 1.0
    mask = np.where(count >= 2, 0.40, np.where(count >= 1, 0.26, 0.0)).astype(np.float32)

    fill = np.zeros((th, tw, 4), dtype=np.uint8)
    fill[..., 0] = 255
    fill[..., 1] = 38
    fill[..., 2] = 38
    fill[..., 3] = np.clip(mask * 255, 0, 255).astype(np.uint8)
    base = Image.alpha_composite(base, Image.fromarray(fill, "RGBA"))

    if show_subtitle_band:
        sx0, sy0, sx1, sy1 = _zone_px(SUBTITLE_BAND_NORM, tw, th)
        band = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        ImageDraw.Draw(band).rectangle([sx0, sy0, sx1, sy1], fill=(255, 220, 60, 52))
        base = Image.alpha_composite(base, band)

    d = ImageDraw.Draw(base, "RGBA")
    for z in UI_ZONES.values():
        bx0, by0, bx1, by1 = _zone_px(z["rect"], tw, th)
        d.rectangle([bx0, by0, bx1 - 1, by1 - 1], outline=(255, 72, 72, 235), width=2)
    if show_subtitle_band:
        sx0, sy0, sx1, sy1 = _zone_px(SUBTITLE_BAND_NORM, tw, th)
        d.rectangle([sx0, sy0, sx1, sy1], outline=(255, 224, 80, 255), width=2)

    if labels:
        fs = max(11, int(round(tw * 0.043)))
        f = _font("bold", fs)
        pad_x, pad_y = 4, 2

        def _label(x: int, y: int, text: str, fg=(255, 255, 255), bg=(0, 0, 0, 190)):
            twd = d.textlength(text, font=f)
            d.rectangle([x, y, x + twd + pad_x * 2, y + fs + pad_y * 2 - 1], fill=bg)
            d.text((x + pad_x, y + pad_y - 1), text, font=f, fill=fg)

        # 상단 배너 라벨
        _label(6, 5, UI_ZONES["top_banner"]["label"], fg=(255, 210, 210))
        # 하단 UI 라벨 — 하단 구역 맨 위
        by0 = int(round(0.72 * th))
        _label(6, min(th - fs - 6, by0 + 4), UI_ZONES["bottom_ui"]["label"], fg=(255, 210, 210))
        # 우측 UI 라벨 — 상단 배너 아래
        rx0 = int(round(0.84 * tw))
        txt = UI_ZONES["right_ui"]["label"]
        twd = int(d.textlength(txt, font=f)) + pad_x * 2
        lx = max(0, min(tw - twd, rx0 + 3))
        _label(lx, int(round(0.24 * th)) + 5, txt, fg=(255, 210, 210))
        if show_subtitle_band:
            sy0 = int(round(SUBTITLE_BAND_NORM[1] * th))
            sx0 = int(round(SUBTITLE_BAND_NORM[0] * tw))
            _label(sx0, max(0, sy0 - fs - 5), "자막 안전", fg=(255, 232, 130),
                   bg=(20, 16, 0, 200))
    return base.convert("RGB")


def _grab_sheet_frames(video_path: str, tmpdir: str, fps: float, thumb_h: int,
                       timeout: int = 300) -> tuple[list[str], list[float], list[tuple[int, int]]]:
    """`fps` 간격으로 프레임을 뽑고 showinfo 타임스탬프를 파싱한다."""
    probe = probe_video(video_path)
    src_w, src_h = probe["width"], probe["height"]
    out_w = max(2, int(round(thumb_h * src_w / src_h / 2.0)) * 2)
    pattern = os.path.join(tmpdir, "f_%05d.png")
    vf = f"fps={fps},showinfo,scale={out_w}:{thumb_h}:flags=lanczos"
    cmd = ["ffmpeg", "-hide_banner", "-v", "info", "-y", "-i", video_path,
           "-vf", vf, "-q:v", "2", pattern]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"QC 프레임 추출 실패: {proc.stderr[-1000:]}")
    files = sorted(os.path.join(tmpdir, f) for f in os.listdir(tmpdir)
                   if f.startswith("f_") and f.endswith(".png"))
    rx = re.compile(r"\[Parsed_showinfo[^\]]*\][^\n]*?\bn:\s*(\d+)[^\n]*?\bpts_time:\s*([0-9]+(?:\.[0-9]+)?)")
    times: list[float] = []
    for line in proc.stderr.splitlines():
        m = rx.search(line)
        if m:
            times.append(float(m.group(2)))
    if len(times) < len(files):
        times = [i / fps for i in range(len(files))]
    return files, times[:len(files)], (out_w, thumb_h)


def _events_for_window(t0: float, t1: float, frame_qc: dict | None) -> list[str]:
    if not frame_qc:
        return []
    tags: list[str] = []
    for j in frame_qc.get("jumps") or []:
        if t0 <= j["time_s"] < max(t1, t0 + 1e-3):
            tags.append("JUMP")
            break
    for f in frame_qc.get("flickers") or []:
        if f["start_s"] < t1 and f["end_s"] > t0:
            tags.append("FLICKER")
            break
    for g in frame_qc.get("single_frame_glitches") or []:
        if t0 <= g["time_s"] < max(t1, t0 + 1e-3):
            tags.append("GLITCH")
            break
    for b in frame_qc.get("black_runs") or []:
        if b["start_s"] < t1 and b["end_s"] > t0:
            tags.append("BLACK")
            break
    return tags


def _embed_guide(frame_path: str, thumb_size: tuple[int, int], tags: Sequence[str],
                 show_subtitle_band: bool = True) -> Image.Image:
    im = Image.open(frame_path).convert("RGB")
    if im.size != thumb_size:
        im = im.resize(thumb_size, Image.LANCZOS)
    guided = draw_ui_guides(im, show_subtitle_band=show_subtitle_band, labels=True)
    if tags:
        d = ImageDraw.Draw(guided, "RGBA")
        f = _font("bold", max(11, int(round(thumb_size[0] * 0.044))))
        x = thumb_size[0] - 6
        y = 6
        colors = {"JUMP": (255, 170, 40), "FLICKER": (255, 60, 60), "GLITCH": (255, 60, 60),
                  "BLACK": (140, 140, 255)}
        for tag in reversed(tags):
            twd = int(d.textlength(tag, font=f)) + 10
            x0 = max(4, x - twd)
            d.rectangle([x0, y, x, y + f.size + 6], fill=(0, 0, 0, 210),
                        outline=colors.get(tag, (255, 255, 255)) + (255,), width=1)
            d.text((x0 + 5, y + 2), tag, font=f, fill=colors.get(tag, (255, 255, 255)))
            y += f.size + 10
    return guided


def extract_qc_sheet(video_path: str, out_png: str | None = None, *,
                     fps: float = 2.0,
                     cols: int | None = None,
                     thumb_h: int = 480,
                     name: str | None = None,
                     frame_qc: dict | None = None,
                     show_subtitle_band: bool = True,
                     max_frames: int = 240,
                     timeout: int = 300) -> dict:
    """2fps(기본) 프레임 + 쇼츠/틱톡 UI 안전영역 빨간 가이드 오버레이 콘택트시트 PNG."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    if fps <= 0:
        raise ValueError("fps는 0보다 커야 합니다")
    probe = probe_video(video_path)
    name = name or os.path.splitext(os.path.basename(video_path))[0]
    out_png = out_png or os.path.join(os.path.dirname(os.path.abspath(video_path)),
                                      f"qc_sheet_{name}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="qc_sheet_") as td:
        files, times, thumb_size = _grab_sheet_frames(video_path, td, fps, thumb_h, timeout=timeout)
        if not files:
            raise RuntimeError(f"QC 프레임이 추출되지 않았습니다: {video_path}")
        if len(files) > max_frames:
            files = files[:max_frames]
            times = times[:max_frames]
        tw, th = thumb_size
        n = len(files)
        if cols is None:
            cols = 4 if n <= 20 else (6 if n <= 48 else 8)
        ncols = max(1, min(int(cols), n))
        nrows = math.ceil(n / ncols)
        pad, gap = 24, 14
        header_h = 124
        label_h = 38
        footer_h = 56
        cell_h = th + label_h
        sheet_w = pad * 2 + ncols * tw + (ncols - 1) * gap
        sheet_h = header_h + nrows * cell_h + (nrows - 1) * gap + footer_h + pad

        bg = (10, 12, 18)
        panel = (20, 23, 32)
        border = (52, 58, 76)
        gold = (240, 190, 90)
        cyan = (110, 220, 235)
        red = (255, 110, 110)
        text_col = (236, 239, 246)
        dim = (150, 157, 172)
        sheet = Image.new("RGB", (sheet_w, sheet_h), bg)
        d = ImageDraw.Draw(sheet)
        f_title = _font("bold", 32)
        f_meta = _font("medium", 20)
        f_tc = _font("bold", 21)
        f_small = _font("medium", 15)
        f_leg = _font("medium", 16)

        d.text((pad, 18), f"UI 안전영역 검수 시트 · {name}", font=f_title, fill=text_col)
        meta_txt = (f"{probe['width']}×{probe['height']} · {probe['fps']:g}fps · "
                    f"{probe['duration_s']:.2f}s · {fps:g}fps 간격 · {n}컷")
        mw = d.textlength(meta_txt, font=f_meta)
        d.text((sheet_w - pad - mw, 28), meta_txt, font=f_meta, fill=cyan)

        # 범례
        ly = 70
        lx = pad
        d.rectangle([lx, ly + 3, lx + 18, ly + 19], fill=(210, 44, 44), outline=red)
        t_red = "빨강 = 유튜브 쇼츠/틱톡 UI 가림 (상단 24% · 하단 28% · 우측 16%)"
        d.text((lx + 26, ly), t_red, font=f_leg, fill=text_col)
        lx += 26 + int(d.textlength(t_red, font=f_leg)) + 26
        d.rectangle([lx, ly + 3, lx + 18, ly + 19], fill=(255, 224, 80), outline=gold)
        t_gold = "노랑 = 자막 안전 밴드 (1080 기준 x60~900 · y1230~1360)"
        d.text((lx + 26, ly), t_gold, font=f_leg, fill=text_col)
        d.line([(pad, header_h - 12), (sheet_w - pad, header_h - 12)], fill=(70, 62, 40), width=2)
        d.line([(pad, header_h - 12), (pad + 260, header_h - 12)], fill=gold, width=2)

        for i, (fp, t) in enumerate(zip(files, times)):
            r, c = divmod(i, ncols)
            x = pad + c * (tw + gap)
            y = header_h + r * (cell_h + gap)
            t_end = times[i + 1] if i + 1 < len(times) else (t + 1.0 / fps)
            tags = _events_for_window(t, max(t_end, t + 1.0 / fps), frame_qc)
            try:
                im = _embed_guide(fp, thumb_size, tags, show_subtitle_band=show_subtitle_band)
            except Exception:
                im = Image.new("RGB", thumb_size, panel)
            sheet.paste(im, (x, y))
            d.rectangle([x - 1, y - 1, x + tw, y + th], outline=border, width=1)
            d.rectangle([x, y + th, x + tw, y + th + label_h], fill=panel)
            d.line([(x, y + th), (x + tw, y + th)], fill=(64, 70, 92), width=1)
            d.text((x + 10, y + th + 7), _tc(t), font=f_tc, fill=gold)
            info_txt = f"{i + 1:02d}/{n:02d} · t={t:.2f}s"
            iw = d.textlength(info_txt, font=f_small)
            d.text((x + tw - iw - 10, y + th + 11), info_txt, font=f_small, fill=dim)

        note = ("※ 빨간 구역(상단 24%·하단 28%·우측 16%)에 핵심 피사체·자막이 걸리면 안 됩니다. "
                "자막은 노란 밴드(y1230~1360, x60~900) 안에 1줄로.")
        d.text((pad, sheet_h - footer_h + 6), note, font=f_leg, fill=dim)
        sheet.save(out_png, compress_level=6)

    return {
        "path": out_png,
        "name": name,
        "fps": fps,
        "interval_s": round(1.0 / fps, 4),
        "frames": n,
        "times_s": [round(t, 3) for t in times],
        "grid": [ncols, nrows],
        "thumb_size": [tw, th],
        "sheet_size": [sheet_w, sheet_h],
        "zones": {k: {"label": v["long"], "rect_norm": list(v["rect"])} for k, v in UI_ZONES.items()},
        "subtitle_band_px_1080": list(SUBTITLE_BAND_PX_1080),
        "bytes": os.path.getsize(out_png),
    }


def _tc(seconds: float) -> str:
    s = max(0.0, float(seconds))
    m = int(s // 60)
    rem = s - m * 60
    return f"{m:02d}:{rem:04.1f}"


# ── ④ ASR 대본 비교 (선택) ────────────────────────────────────────────────
def _norm_text(s: str) -> str:
    s = s.replace(" ", "")
    return re.sub(r"[\.,!?…·:;\"'“”‘’()\[\]\-–—~]", "", s)


def _decode_audio_16k(path: str, timeout: int = 300) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"]
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"오디오 디코드 실패: {proc.stderr.decode('utf-8', 'ignore')[-500:]}")
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32).copy()


def compare_asr(media_path: str, script: str | Sequence, *,
                model_size: str = "small",
                language: str | None = "ko",
                beam_size: int = 5,
                threshold: float = 0.85,
                compute_type: str = "int8",
                device: str = "cpu",
                timeout: int = 900) -> dict:
    """faster-whisper 로컬 ASR 받아쓰기 → 대본과 정규화 유사도 비교(선택 기능)."""
    if isinstance(script, str):
        lines = [script]
    else:
        lines = []
        for it in script:
            if isinstance(it, dict):
                lines.append(str(it.get("text", "")))
            else:
                lines.append(str(it))
    script_text = " ".join(x.strip() for x in lines if str(x).strip())
    try:
        from faster_whisper import WhisperModel  # lazy import (선택 의존성)
    except Exception as exc:  # pragma: no cover
        return {"available": False, "error": f"faster_whisper 미설치: {exc}",
                "script_text": script_text}
    t0 = time.time()
    audio = _decode_audio_16k(media_path, timeout=timeout)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    seg_iter, info = model.transcribe(
        audio, language=language or None, beam_size=beam_size, vad_filter=False)
    segments = []
    for s in seg_iter:
        segments.append({"start": round(float(s.start), 2), "end": round(float(s.end), 2),
                         "text": (s.text or "").strip()})
    asr_text = " ".join(s["text"] for s in segments if s["text"]).strip()
    na, ns = _norm_text(asr_text), _norm_text(script_text)
    sim = difflib.SequenceMatcher(None, na, ns).ratio() if (na or ns) else 0.0
    per_line = []
    for ln in lines:
        n_ln = _norm_text(ln)
        if not n_ln:
            continue
        best, best_txt = 0.0, ""
        for seg in segments:
            r = difflib.SequenceMatcher(None, _norm_text(seg["text"]), n_ln).ratio()
            if r > best:
                best, best_txt = r, seg["text"]
        per_line.append({"line": ln, "best_sim": round(best, 3), "best_segment": best_txt})
    return {
        "available": True,
        "model": f"faster-whisper {model_size} ({device}, {compute_type})",
        "language": getattr(info, "language", language),
        "threshold": threshold,
        "script_text": script_text,
        "asr_text": asr_text,
        "similarity": round(sim, 3),
        "match": bool(sim >= threshold),
        "segments": segments,
        "per_line": per_line,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ── 통합 검수 ─────────────────────────────────────────────────────────────
def audit(video_path: str, out_json: str | None = None, *,
          sheet: bool = True,
          sheet_png: str | None = None,
          sheet_fps: float = 2.0,
          cols: int | None = None,
          thumb_h: int = 480,
          script: str | Sequence | None = None,
          script_file: str | None = None,
          asr: bool = True,
          asr_model: str = "small",
          asr_language: str = "ko",
          asr_threshold: float = 0.85,
          frame_qc: bool = True,
          thresholds: dict | None = None,
          timeout: int = 900) -> dict:
    """MP4 1개를 종합 검수하고 JSON 리포트를 반환(+파일 저장)."""
    t_start = time.time()
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    video_path = os.path.abspath(video_path)
    probe = probe_video(video_path)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    if out_json is None:
        out_json = os.path.join(os.path.dirname(video_path), f"{stem}_qc_report.json")
    elif os.path.isdir(out_json):
        out_json = os.path.join(out_json, f"{stem}_qc_report.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)

    report: dict[str, Any] = {
        "ok": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input": video_path,
        "video": probe,
        "aspect": {
            "ratio": round(probe["width"] / probe["height"], 4) if probe["height"] else None,
            "is_vertical_9_16": bool(probe["height"] and
                                     abs(probe["width"] / probe["height"] - 9 / 16) < 0.02),
        },
        "safe_zones": {
            "ui_zones_norm": {k: {"label": v["long"], "rect": list(v["rect"])}
                              for k, v in UI_ZONES.items()},
            "subtitle_band_px_1080": list(SUBTITLE_BAND_PX_1080),
        },
        "audio": None,
        "frame_qc": None,
        "sheet": None,
        "asr": None,
        "checks": [],
        "issues": [],
        "pass": False,
    }

    # ② 음량
    report["audio"] = measure_loudness(video_path, timeout=timeout)

    # ③ 프레임 급변
    if frame_qc:
        kw = dict(thresholds or {})
        report["frame_qc"] = detect_frame_issues(video_path, timeout=timeout, **kw)

    # ① 2fps UI 가이드 콘택트시트
    if sheet:
        report["sheet"] = extract_qc_sheet(
            video_path, sheet_png, fps=sheet_fps, cols=cols, thumb_h=thumb_h,
            name=stem, frame_qc=report["frame_qc"], timeout=timeout)

    # ④ ASR 대본 비교 (선택)
    if script is None and script_file:
        with open(script_file, encoding="utf-8") as fh:
            script = [ln.strip() for ln in fh if ln.strip()]
    if script is not None and asr:
        report["asr"] = compare_asr(video_path, script, model_size=asr_model,
                                    language=asr_language, threshold=asr_threshold,
                                    timeout=timeout)

    # 판정
    checks = report["checks"]
    issues = report["issues"]
    checks.append({"name": "video_probe", "ok": probe["duration_s"] > 0 and probe["width"] > 0,
                   "detail": f"{probe['width']}×{probe['height']} · {probe['fps']}fps · "
                             f"{probe['duration_s']}s · {probe['frames']}f"})
    checks.append({"name": "aspect_9_16", "ok": report["aspect"]["is_vertical_9_16"],
                   "detail": f"비율 {report['aspect']['ratio']} (9:16={'예' if report['aspect']['is_vertical_9_16'] else '아니오'})"})
    if not report["aspect"]["is_vertical_9_16"]:
        issues.append("세로 9:16 비율이 아님")

    au = report["audio"]
    if au.get("has_audio"):
        checks.append({"name": "loudness_lufs", "ok": au["loudness_ok"],
                       "detail": f"I={au['integrated_lufs']} LUFS (목표 {TARGET_LUFS}±{LUFS_TOLERANCE})"})
        checks.append({"name": "true_peak", "ok": au["true_peak_ok"],
                       "detail": f"TP={au['true_peak_dbfs']} dBFS (상한 {TARGET_TP_DBFS})"})
        if not au["loudness_ok"]:
            issues.append(f"음량 기준 이탈: {au['integrated_lufs']} LUFS")
        if not au["true_peak_ok"]:
            issues.append(f"True Peak 초과: {au['true_peak_dbfs']} dBFS")
    else:
        checks.append({"name": "has_audio", "ok": False, "detail": "오디오 스트림 없음"})
        issues.append("오디오 스트림 없음")

    fq = report["frame_qc"]
    if fq:
        black_ok = len(fq["black_runs"]) == 0
        checks.append({"name": "black_frames", "ok": black_ok,
                       "detail": f"{len(fq['black_runs'])}구간 · {fq['summary']['black_total_s']}s"})
        if not black_ok:
            issues.append(f"흑프레임 {len(fq['black_runs'])}구간")
        flick_ok = len(fq["flickers"]) == 0
        checks.append({"name": "flicker", "ok": flick_ok,
                       "detail": f"{len(fq['flickers'])}구간"})
        if not flick_ok:
            issues.append(f"플리커 {len(fq['flickers'])}구간")
        glitch_ok = len(fq["single_frame_glitches"]) == 0
        checks.append({"name": "single_frame_glitch", "ok": glitch_ok,
                       "detail": f"{len(fq['single_frame_glitches'])}건"})
        if not glitch_ok:
            issues.append(f"단발 이상 프레임 {len(fq['single_frame_glitches'])}건")
        checks.append({"name": "scene_jumps_info", "ok": True,
                       "detail": f"점프/컷 {len(fq['jumps'])}건 (정보성 — 하드컷은 정상)"})

    if report["sheet"]:
        sh = report["sheet"]
        checks.append({"name": "ui_guide_sheet", "ok": os.path.exists(sh["path"]),
                       "detail": f"{sh['path']} ({sh['frames']}컷, {sh['fps']:g}fps, "
                                 f"{sh['sheet_size'][0]}×{sh['sheet_size'][1]})"})

    asr_r = report["asr"]
    if asr_r is not None:
        if asr_r.get("available"):
            checks.append({"name": "asr_script", "ok": bool(asr_r["match"]),
                           "detail": f"유사도 {asr_r['similarity']} (기준 ≥ {asr_r['threshold']})"})
            if not asr_r["match"]:
                issues.append(f"ASR 대본 유사도 {asr_r['similarity']} < {asr_r['threshold']}")
        else:
            checks.append({"name": "asr_script", "ok": False,
                           "detail": asr_r.get("error", "ASR 사용 불가")})
            issues.append("ASR 사용 불가")

    report["pass"] = all(c["ok"] for c in checks
                         if c["name"] not in ("aspect_9_16", "scene_jumps_info"))
    report["elapsed_s"] = round(time.time() - t_start, 2)

    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    report["report_path"] = out_json
    return report


def find_sample_clip() -> str:
    if os.path.isdir(_SAMPLE_DIR):
        names = sorted(f for f in os.listdir(_SAMPLE_DIR) if f.lower().endswith(".mp4"))
        if names:
            return os.path.join(_SAMPLE_DIR, names[0])
    raise FileNotFoundError(
        f"샘플 클립이 없습니다: {_SAMPLE_DIR} — -i 로 입력 영상 경로를 지정하거나 VIDEO_KIT_SAMPLE_DIR 를 설정하세요."
    )


def demo(input_path: str | None = None, out_dir: str | None = None) -> dict:
    clip = input_path or find_sample_clip()
    out_dir = os.path.abspath(out_dir or _OUT)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(clip))[0]
    return audit(clip,
                 out_json=os.path.join(out_dir, f"qc_report_{stem}.json"),
                 sheet_png=os.path.join(out_dir, f"qc_sheet_{stem}.png"),
                 sheet_fps=2.0, frame_qc=True, asr=False)


def _fmt_report(rep: dict) -> str:
    v = rep["video"]
    au = rep["audio"]
    fq = rep["frame_qc"]
    lines = [
        f"🎯 QC 검수 — {'PASS ✅' if rep['pass'] else 'FAIL ❌'} · {rep['input']}",
        f"   스펙: {v['width']}×{v['height']} · {v['fps']:g}fps · {v['duration_s']:.2f}s · {v['frames']}f · "
        f"{v['bytes'] / 1e6:.2f}MB",
    ]
    if au and au.get("has_audio"):
        lines.append(
            f"   음량: I={au['integrated_lufs']} LUFS ({'OK' if au['loudness_ok'] else 'NG'}) · "
            f"TP={au['true_peak_dbfs']} dBFS ({'OK' if au['true_peak_ok'] else 'NG'}) · LRA={au.get('lra_lu')}")
    else:
        lines.append("   음량: 오디오 없음")
    if fq:
        s = fq["summary"]
        lines.append(
            f"   프레임: {fq['frames_analyzed']}프레임 · 점프 {s['jump_count']} · 플리커 {s['flicker_runs']} · "
            f"단발이상 {s['single_frame_glitches']} · 흑프레임 {s['black_runs']}구간({s['black_total_s']}s)")
    if rep.get("sheet"):
        sh = rep["sheet"]
        lines.append(f"   🖼 UI 가이드 시트: {sh['path']} ({sh['frames']}컷 · "
                     f"{sh['sheet_size'][0]}×{sh['sheet_size'][1]})")
    if rep.get("asr"):
        a = rep["asr"]
        if a.get("available"):
            lines.append(f"   ASR: 유사도 {a['similarity']} ({'일치' if a['match'] else '불일치'}) — {a['asr_text'][:80]}")
        else:
            lines.append(f"   ASR: {a.get('error')}")
    lines.append(f"   리포트: {rep['report_path']}")
    if rep["issues"]:
        lines.append("   ⚠ 이슈: " + " / ".join(rep["issues"]))
    lines.append("# Guide & Templates: https://kmong.com/gig/929015")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="qc_audit_kit",
        description="쇼츠/릴스 업로드 전 자동 검수 — 2fps UI 가이드 시트 · ffprobe/ebur128 · 프레임 급변 · ASR 대본 비교")
    ap.add_argument("-i", "--input", help="검수할 MP4 경로")
    ap.add_argument("--out", default=None, help="리포트 JSON 경로(또는 디렉터리)")
    ap.add_argument("--sheet", default=None, help="UI 가이드 콘택트시트 PNG 경로")
    ap.add_argument("--fps", type=float, default=2.0, help="시트 프레임 간격 fps (기본 2fps=0.5s)")
    ap.add_argument("--cols", type=int, default=None, help="시트 열 수(기본 자동)")
    ap.add_argument("--thumb-h", type=int, default=480)
    ap.add_argument("--script", default=None, help="대본 텍스트(ASR 비교용)")
    ap.add_argument("--script-file", default=None, help="대본 텍스트 파일 경로")
    ap.add_argument("--asr-model", default="small", help="faster-whisper 모델(기본 small)")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--asr-threshold", type=float, default=0.85)
    ap.add_argument("--no-asr", action="store_true", help="ASR 비교 생략")
    ap.add_argument("--no-sheet", action="store_true", help="콘택트시트 생성 생략")
    ap.add_argument("--no-frame-qc", action="store_true", help="프레임 급변 분석 생략")
    ap.add_argument("--demo", action="store_true", help="샘플 클립으로 데모 검수")
    ap.add_argument("--json", action="store_true", help="리포트 JSON 전체를 stdout 으로 출력")
    a = ap.parse_args(list(argv) if argv is not None else None)

    if a.demo:
        rep = demo(input_path=a.input)
    else:
        if not a.input:
            ap.error("-i/--input 이 필요합니다 (또는 --demo)")
        rep = audit(
            a.input, out_json=a.out, sheet=not a.no_sheet, sheet_png=a.sheet,
            sheet_fps=a.fps, cols=a.cols, thumb_h=a.thumb_h,
            script=a.script, script_file=a.script_file, asr=not a.no_asr,
            asr_model=a.asr_model, asr_language=a.lang, asr_threshold=a.asr_threshold,
            frame_qc=not a.no_frame_qc,
        )
    if a.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(_fmt_report(rep))
    return 0 if rep["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
