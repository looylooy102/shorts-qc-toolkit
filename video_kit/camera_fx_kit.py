"""camera_fx_kit — FFmpeg 후처리 카메라 워킹 4종 + 분할 컷 연결(concat).

AI 영상 생성 단계에서는 일반 속도·고정 클립만 뚑고 **FFmpeg 필터로 후처리**하는 항목이다
(뭉개짐·왜곡 방지 + 초 단위 타이밍 정확 제어).

  ┌ 번호 ─ 항목 ────────── 필터 ───────────────────────────────────────────────┐
  │ 39    슬로 줌인        zoompan  천천히 확대 (고정샷 원본 → 부드러운 당김)   │
  │ 40·41 크래시 줌        zoompan  짧은 구간(기본 0.24s)에 급격한 확대         │
  │ 62    스피드 램프      setpts + atempo  구간별 배속(정속→슬로모션→정속)     │
  │ 63    임팩트 셰이크    crop 오프셋 2~4프레임 진동 (pre-scale 후 crop 이동)  │
  │ 분할 컷 연결          concat_cuts — 무손실(-c copy) / 균일 스펙 재인코딩    │
  └──────────────────────────────────────────────────────────────────────────┘

세로 9:16(1080×1920 / 720×1280) 비율을 유지하며, 카메라 효과는 오디오 타임라인을 건드리지 않고
speed_ramp 는 구간별 `atempo`로 오디오 길이를 영상과 정확히 맞춘다.

import API
    from video_kit import camera_fx_kit as cfx

    cfx.slow_zoom_in("in.mp4", "out.mp4", zoom=(1.0, 1.15), size=(1080, 1920))
    cfx.crash_zoom("in.mp4", "out.mp4", at=1.2, ramp=0.24, zoom=1.7)
    cfx.speed_ramp("in.mp4", "out.mp4", at=2.0, window=0.6, slow=0.3)
    cfx.impact_shake("in.mp4", "out.mp4", at=2.0, frames=4, amplitude=18)
    cfx.concat_cuts(["c1.mp4", "c2.mp4", "c3.mp4"], "joined.mp4", mode="uniform")

CLI
    python3 -m video_kit.camera_fx_kit slow-zoom -i in.mp4 -o out.mp4 --zoom 1.15
    python3 -m video_kit.camera_fx_kit crash-zoom -i in.mp4 -o out.mp4 --at 1.2
    python3 -m video_kit.camera_fx_kit speed-ramp -i in.mp4 -o out.mp4 --at 2.0 --slow 0.3
    python3 -m video_kit.camera_fx_kit impact-shake -i in.mp4 -o out.mp4 --at 2.0 --frames 4
    python3 -m video_kit.camera_fx_kit concat -i a.mp4 b.mp4 -o joined.mp4 --mode uniform
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from typing import Iterable, Sequence

from .video_upscale_fps_kit import probe_video

__all__ = [
    "B_GROUP_ITEMS", "SIZE_1080", "SIZE_720",
    "slow_zoom_in", "crash_zoom", "speed_ramp", "impact_shake",
    "plan_speed_ramp", "concat_cuts", "probe_specs", "main",
]

SIZE_1080 = (1080, 1920)     # 세로 9:16 마스터
SIZE_720 = (720, 1280)       # 세로 9:16 경량/yt720

B_GROUP_ITEMS = {
    39: {"name": "슬로 줌인", "en": "Slow Zoom In", "fn": "slow_zoom_in"},
    "40·41": {"name": "크래시 줌", "en": "Crash Zoom", "fn": "crash_zoom"},
    62: {"name": "스피드 램프", "en": "Speed Ramp", "fn": "speed_ramp"},
    63: {"name": "임팩트 셰이크", "en": "Impact Shake", "fn": "impact_shake"},
}


# ── 공통 헬퍼 ─────────────────────────────────────────────────────────────
def _even(v: float) -> int:
    n = int(round(v))
    return n if n % 2 == 0 else n + 1


def _fmt(x: float) -> str:
    return f"{float(x):.6g}"


def _run_ffmpeg(cmd: list[str], timeout: int = 1200) -> float:
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 실패(exit {proc.returncode}): {' '.join(cmd[:8])} …\n"
                           f"{proc.stderr[-1800:]}")
    return round(time.time() - t0, 2)


def _fit_scale(w: int, h: int, src_w: int, src_h: int, fit: str = "pad") -> str:
    """소스 비율 유지 — pad(검은 여백) 또는 cover(가운데 크롭)로 목표 W×H에 맞춘다."""
    aspect_ok = src_h > 0 and abs((src_w / src_h) - (w / h)) < 0.005
    if aspect_ok:
        return f"scale={w}:{h}:flags=lanczos"
    if fit == "cover":
        return (f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=increase,"
                f"crop={w}:{h}")
    return (f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black")


def _stream_info(path: str) -> dict:
    """컨테이너/스트림 별 길이와 A/V 싱크 차이(ms)를 잰다."""
    cmd = ["ffprobe", "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", path]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = data.get("format", {})

    def _fl(s, key, default=None):
        val = (s or {}).get(key, default)
        try:
            return float(val) if val not in (None, "N/A") else None
        except (TypeError, ValueError):
            return None

    vd = _fl(v, "duration") or _fl(fmt, "duration")
    ad = _fl(a, "duration") if a else None
    delta = round(abs(vd - ad) * 1000.0, 1) if (vd is not None and ad is not None) else None
    return {"container_duration_s": _fl(fmt, "duration"),
            "video_duration_s": round(vd, 4) if vd is not None else None,
            "audio_duration_s": round(ad, 4) if ad is not None else None,
            "audio_video_delta_ms": delta}


def _video_dur(src: dict) -> float:
    """영상 스트림 길이(오디오가 더 길 때 컨테이너 길이에 끌려가지 않도록)."""
    cands = [x for x in (src.get("stream_duration_s"), src.get("duration_s")) if x and x > 0]
    return float(min(cands)) if cands else 0.0


def _align_audio_if_needed(path: str, video_dur: float | None = None,
                           audio_bitrate: str = "192k", timeout: int = 300) -> dict:
    """오디오가 영상보다 15ms 넘게 길거나 짧으면 영상 길이에 맞춰 오디오만 잘라/맞춘다."""
    info = _stream_info(path)
    vd = video_dur if video_dur is not None else info.get("video_duration_s")
    ad = info.get("audio_duration_s")
    if vd is None or ad is None or abs(ad - vd) <= 0.015:
        return info
    tmp = path + ".align.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", path,
           "-map", "0:v:0", "-map", "0:a:0",
           "-c:v", "copy",
           "-af", f"atrim=duration={vd:.6f},asetpts=PTS-STARTPTS",
           "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-ac", "2",
           "-movflags", "+faststart", tmp]
    _run_ffmpeg(cmd, timeout=timeout)
    os.replace(tmp, path)
    return _stream_info(path)


def _resolve_size(src: dict, size: tuple[int, int] | None) -> tuple[int, int]:
    w, h = size if size else (src["width"], src["height"])
    w, h = _even(w), _even(h)
    if w <= 0 or h <= 0:
        raise ValueError(f"목표 크기가 잘못됐습니다: {size}")
    return w, h


def _resolve_fps(src: dict, fps: float | None) -> float:
    if fps is None:
        fps = float(src.get("fps") or 30.0)
    if fps <= 0:
        raise ValueError(f"fps가 잘못됐습니다: {fps}")
    return float(fps)


def _default_out(input_path: str, tag: str, W: int | None = None, H: int | None = None) -> str:
    d = os.path.dirname(os.path.abspath(input_path))
    stem = os.path.splitext(os.path.basename(input_path))[0]
    suffix = f"_{W}x{H}" if W and H else ""
    return os.path.join(d, f"{stem}_{tag}{suffix}.mp4")


def _audio_args(has_audio: bool, bitrate: str = "192k") -> list[str]:
    if not has_audio:
        return ["-an"]
    return ["-c:a", "aac", "-b:a", bitrate, "-ar", "48000", "-ac", "2"]


def _ease_expr(p: str, ease: str) -> str:
    """0..1 구간 변수 p 문자열 → 0..1 이징 식."""
    if ease in ("linear", "none"):
        return p
    if ease in ("smooth", "smoothstep", "ease_in_out"):
        return f"(3*pow({p},2)-2*pow({p},3))"
    if ease in ("ease_out", "ease_out_cubic", "out"):
        return f"(1-pow(1-{p},3))"
    if ease in ("ease_out_expo", "out_expo"):
        return f"min(1,1-pow(2,-10*{p}))"
    if ease in ("ease_in", "ease_in_cubic", "in"):
        return f"pow({p},3)"
    raise ValueError(f"알 수 없는 ease: {ease!r} "
                     "(linear|smooth|ease_out|ease_out_expo|ease_in)")


def _zoompan_exprs(n_frames: int, start_zoom: float, end_zoom: float, ease: str,
                   cx: float, cy: float, at_frame: int = 0, ramp_frames: int | None = None,
                   hold: bool = True) -> tuple[str, str, str]:
    """zoompan z/x/y 식 생성 (d=1, on = 출력 프레임 인덱스)."""
    if not (0.5 <= start_zoom <= 8.0 and 0.5 <= end_zoom <= 8.0):
        raise ValueError("zoom 범위는 0.5~8.0 입니다.")
    if at_frame <= 0 and ramp_frames is None:
        den = max(1, n_frames - 1)
        p = f"min(1,on/{den})"
        e = _ease_expr(p, ease)
        z = f"({_fmt(start_zoom)}+({_fmt(end_zoom)}-{_fmt(start_zoom)})*{e})"
    else:
        s = max(0, int(at_frame))
        r = max(1, int(ramp_frames or 1))
        base = f"min(1,max(0,(on-{s})/{r}))"
        e = _ease_expr(base, ease)
        if hold:
            z = (f"if(lt(on,{s}),{_fmt(start_zoom)},"
                 f"if(lt(on,{s + r}),{_fmt(start_zoom)}+({_fmt(end_zoom)}-{_fmt(start_zoom)})*{e},"
                 f"{_fmt(end_zoom)}))")
        else:
            # 램프 상승 후 다시 시작 줌으로 복귀
            z = (f"if(lt(on,{s}),{_fmt(start_zoom)},"
                 f"if(lt(on,{s + r}),{_fmt(start_zoom)}+({_fmt(end_zoom)}-{_fmt(start_zoom)})*{e},"
                 f"if(lt(on,{s + 2 * r}),{_fmt(end_zoom)}+({_fmt(start_zoom)}-{_fmt(end_zoom)})*"
                 f"min(1,max(0,(on-{s + r})/{r})),{_fmt(start_zoom)})))")
    cx = min(1.0, max(0.0, float(cx)))
    cy = min(1.0, max(0.0, float(cy)))
    x = f"max(0,min(iw-iw/zoom,{_fmt(cx)}*iw-(iw/zoom)/2))"
    y = f"max(0,min(ih-ih/zoom,{_fmt(cy)}*ih-(ih/zoom)/2))"
    return z, x, y


# ── 39. 슬로 줌인 ─────────────────────────────────────────────────────────
def slow_zoom_in(input_path: str, output_path: str | None = None, *,
                 zoom: float | Sequence[float] = (1.0, 1.12),
                 size: tuple[int, int] | None = None,
                 fps: float | None = None,
                 cx: float = 0.5, cy: float = 0.5,
                 ease: str = "smooth",
                 fit: str = "pad",
                 supersample: bool = True,
                 crf: int = 17, preset: str = "medium",
                 audio_bitrate: str = "192k",
                 timeout: int = 1200,
                 overwrite: bool = True) -> dict:
    """39. 슬로 줌인 — 17번 고정샷 원본을 zoompan 으로 천천히 확대한다.

    zoom: 최종 배율(float) 또는 (시작, 끝) 배율. 예) 1.15 / (1.0, 1.15)
    size: (W, H). None이면 원본 해상도 유지(9:16 원본이면 그대로).
    """
    # 입력 경로 검증 먼저
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    src = probe_video(input_path)
    W, H = _resolve_size(src, size)
    fps_f = _resolve_fps(src, fps)
    if isinstance(zoom, (int, float)):
        z0, z1 = 1.0, float(zoom)
    else:
        z0, z1 = float(zoom[0]), float(zoom[1])
    if z0 <= 0 or z1 <= 0:
        raise ValueError("zoom 값은 0보다 커야 합니다.")
    if abs(z1 - z0) < 1e-4:
        raise ValueError("slow_zoom_in: 시작/끝 zoom 차이가 없습니다.")
    if output_path is None:
        output_path = _default_out(input_path, "slow_zoom", W, H)
    output_path = os.path.abspath(output_path)
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # 출력 프레임 수 — 영상 스트림 길이 유지 (zoompan 은 d=1 로 1:1 변환)
    n_in = int(round(_video_dur(src) * fps_f))
    n_frames = max(1, n_in)
    zoompan_fps = _fmt(fps_f)
    pre_w, pre_h = (W * 2, H * 2) if supersample else (W, H)
    scale_pre = _fit_scale(pre_w, pre_h, src["width"], src["height"], fit)
    z_expr, x_expr, y_expr = _zoompan_exprs(n_frames, z0, z1, ease, cx, cy)
    vf = (f"fps={zoompan_fps},{scale_pre},"
          f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={W}x{H}:fps={zoompan_fps}")
    filters = vf.split(",")

    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", input_path,
           "-map", "0:v:0"] + (["-map", "0:a:0"] if src["has_audio"] else []) + [
        "-vf", vf,
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-r", zoompan_fps,
        "-frames:v", str(n_frames),
    ] + _audio_args(src["has_audio"], audio_bitrate) + [
        "-movflags", "+faststart", output_path,
    ]
    elapsed = _run_ffmpeg(cmd, timeout=timeout)
    _align_audio_if_needed(output_path, n_frames / fps_f, audio_bitrate, timeout)
    out = probe_video(output_path)
    av = _stream_info(output_path)
    return {
        "ok": True, "fn": "slow_zoom_in", "item": 39,
        "input": os.path.abspath(input_path), "output": output_path,
        "params": {"zoom": [z0, z1], "size": [W, H], "fps": fps_f, "cx": cx, "cy": cy,
                   "ease": ease, "fit": fit, "supersample": supersample, "crf": crf,
                   "preset": preset},
        "source": src, "result": out, "av": av,
        "frames": n_frames, "filters": filters, "cmd": cmd,
        "elapsed_s": elapsed, "bytes": os.path.getsize(output_path),
    }


# ── 40·41. 크래시 줌 ───────────────────────────────────────────────────────
def crash_zoom(input_path: str, output_path: str | None = None, *,
               at: float | None = None,
               ramp: float = 0.24,
               zoom: float = 1.8, start_zoom: float = 1.0,
               hold: bool = True,
               size: tuple[int, int] | None = None,
               fps: float | None = None,
               cx: float = 0.5, cy: float = 0.5,
               ease: str = "ease_out",
               fit: str = "pad",
               supersample: bool = True,
               crf: int = 17, preset: str = "medium",
               audio_bitrate: str = "192k",
               timeout: int = 1200,
               overwrite: bool = True) -> dict:
    """40·41. 크래시 줌 — at 시점부터 ramp 초 동안 급격히 확대(기본 1.0→1.8)."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    src = probe_video(input_path)
    W, H = _resolve_size(src, size)
    fps_f = _resolve_fps(src, fps)
    n_frames = max(1, int(round(_video_dur(src) * fps_f)))
    dur = n_frames / fps_f
    if at is None:
        at = round(dur * 0.45, 3)
    if ramp <= 0:
        raise ValueError("ramp(초)는 0보다 커야 합니다.")
    if at < 0:
        at = 0.0
    s_frame = int(round(at * fps_f))
    r_frames = max(1, int(round(ramp * fps_f)))
    zoompan_fps = _fmt(fps_f)
    pre_w, pre_h = (W * 2, H * 2) if supersample else (W, H)
    scale_pre = _fit_scale(pre_w, pre_h, src["width"], src["height"], fit)
    z_expr, x_expr, y_expr = _zoompan_exprs(
        n_frames, float(start_zoom), float(zoom), ease, cx, cy,
        at_frame=s_frame, ramp_frames=r_frames, hold=hold)
    vf = (f"fps={zoompan_fps},{scale_pre},"
          f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={W}x{H}:fps={zoompan_fps}")
    filters = vf.split(",")

    if output_path is None:
        output_path = _default_out(input_path, "crash_zoom", W, H)
    output_path = os.path.abspath(output_path)
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", input_path,
           "-map", "0:v:0"] + (["-map", "0:a:0"] if src["has_audio"] else []) + [
        "-vf", vf,
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-r", zoompan_fps,
        "-frames:v", str(n_frames),
    ] + _audio_args(src["has_audio"], audio_bitrate) + [
        "-movflags", "+faststart", output_path,
    ]
    elapsed = _run_ffmpeg(cmd, timeout=timeout)
    _align_audio_if_needed(output_path, n_frames / fps_f, audio_bitrate, timeout)
    out = probe_video(output_path)
    av = _stream_info(output_path)
    return {
        "ok": True, "fn": "crash_zoom", "item": "40·41",
        "input": os.path.abspath(input_path), "output": output_path,
        "params": {"at_s": round(at, 3), "ramp_s": ramp, "ramp_frames": r_frames,
                   "start_frame": s_frame, "zoom": [float(start_zoom), float(zoom)],
                   "hold": hold, "ease": ease, "size": [W, H], "fps": fps_f,
                   "cx": cx, "cy": cy, "crf": crf, "preset": preset},
        "source": src, "result": out, "av": av,
        "frames": n_frames, "filters": filters, "cmd": cmd,
        "elapsed_s": elapsed, "bytes": os.path.getsize(output_path),
    }


# ── 62. 스피드 램프 ────────────────────────────────────────────────────────
def plan_speed_ramp(duration: float, *, at: float | None = None,
                    window: float = 0.6, slow: float = 0.30,
                    ramp: float = 0.12, ramp_steps: int = 2) -> list[tuple[float, float, float]]:
    """스피드 램프 구간 계획 — [(src_t0, src_t1, speed)] (원본 시간 기준).

    at: 결정적 순간(초, 슬로모션 창의 중심). None이면 길이의 중앙.
    window: 슬로모션 구간 길이(원본 초). slow: 슬로모션 배속(0.3 = 0.3배속).
    ramp: 정속↔슬로모션 사이 완충 구간(원본 초). ramp_steps: 완충을 나누는 단계 수.
    """
    if duration <= 0:
        raise ValueError("duration은 0보다 커야 합니다.")
    if slow <= 0:
        raise ValueError("slow 배속은 0보다 커야 합니다.")
    if window <= 0:
        raise ValueError("window는 0보다 커야 합니다.")
    if at is None:
        at = duration * 0.5
    at = min(max(float(at), 0.0), duration)
    lo = max(0.0, at - window / 2.0)
    hi = min(duration, at + window / 2.0)
    if hi - lo < 1e-4:
        lo = max(0.0, min(duration - 1e-3, at))
        hi = min(duration, lo + 1e-3)
    ramp_in_lo = max(0.0, lo - ramp)
    ramp_out_hi = min(duration, hi + ramp)
    steps = max(1, int(ramp_steps))
    plan: list[tuple[float, float, float]] = []

    def add(t0: float, t1: float, sp: float) -> None:
        if t1 - t0 > 1e-5:
            plan.append((round(t0, 4), round(t1, 4), round(sp, 4)))

    # 정속 도입부
    add(0.0, ramp_in_lo, 1.0)
    # 감속 완충(기하 보간: 1.0 → slow)
    if lo - ramp_in_lo > 1e-5:
        span = (lo - ramp_in_lo) / steps
        for k in range(steps):
            frac = (k + 1) / steps
            sp = 1.0 * (slow / 1.0) ** frac
            add(ramp_in_lo + k * span, ramp_in_lo + (k + 1) * span, sp)
    # 슬로모션
    add(lo, hi, slow)
    # 가속 완충(기하 보간: slow → 1.0)
    if ramp_out_hi - hi > 1e-5:
        span = (ramp_out_hi - hi) / steps
        for k in range(steps):
            frac = (k + 1) / steps
            sp = slow * (1.0 / slow) ** frac
            add(hi + k * span, hi + (k + 1) * span, sp)
    # 정속 마무리
    add(ramp_out_hi, duration, 1.0)
    return plan


def _atempo_chain(speed: float) -> str:
    """atempo 필터는 0.5~2.0 배율만 허용하므로 범위 밖은 체인으로 나눈다."""
    if speed <= 0:
        raise ValueError("speed는 0보다 커야 합니다.")
    parts: list[str] = []
    s = float(speed)
    while s < 0.5 - 1e-9:
        parts.append("0.5")
        s /= 0.5
    while s > 2.0 + 1e-9:
        parts.append("2.0")
        s /= 2.0
    parts.append(_fmt(s))
    return ",".join(f"atempo={p}" for p in parts)


def speed_ramp(input_path: str, output_path: str | None = None, *,
               at: float | None = None,
               window: float = 0.6,
               slow: float = 0.30,
               ramp: float = 0.12,
               ramp_steps: int = 2,
               segments: Sequence[tuple[float, float, float]] | None = None,
               size: tuple[int, int] | None = None,
               fps: float | None = None,
               fit: str = "pad",
               crf: int = 17, preset: str = "medium",
               audio_bitrate: str = "192k",
               timeout: int = 1200,
               overwrite: bool = True) -> dict:
    """62. 스피드 램프 — 정속 → 결정적 순간 슬로모션 → 다시 정속 (setpts + atempo 구간 분할).

    segments 를 직접 주면 [(src_t0, src_t1, speed), ...] 로 덮어쓴다.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    src = probe_video(input_path)
    W, H = _resolve_size(src, size)
    fps_f = _resolve_fps(src, fps)
    dur = float(_video_dur(src))
    if segments is None:
        plan = plan_speed_ramp(dur, at=at, window=window, slow=slow, ramp=ramp,
                               ramp_steps=ramp_steps)
    else:
        plan = [(round(float(a), 4), round(float(b), 4), round(float(s), 4))
                for a, b, s in segments]
    if not plan:
        raise ValueError("스피드 램프 구간이 비어 있습니다.")
    for a, b, s in plan:
        if b <= a or s <= 0:
            raise ValueError(f"구간 오류: {(a, b, s)}")
    expected_duration = sum((b - a) / s for a, b, s in plan)
    if output_path is None:
        output_path = _default_out(input_path, "speed_ramp", W, H)
    output_path = os.path.abspath(output_path)
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    scale_fit = _fit_scale(W, H, src["width"], src["height"], fit)
    parts: list[str] = []
    v_labels: list[str] = []
    a_labels: list[str] = []
    has_audio = bool(src["has_audio"])
    for i, (t0, t1, sp) in enumerate(plan):
        parts.append(
            f"[0:v:0]trim=start={_fmt(t0)}:end={_fmt(t1)},setpts=(PTS-STARTPTS)/{_fmt(sp)}[v{i}]")
        v_labels.append(f"[v{i}]")
        if has_audio:
            parts.append(
                f"[0:a:0]atrim=start={_fmt(t0)}:end={_fmt(t1)},asetpts=PTS-STARTPTS,"
                f"{_atempo_chain(sp)}[a{i}]")
            a_labels.append(f"[a{i}]")
    n = len(plan)
    if has_audio:
        # 비디오 N개 + 오디오 N개를 교차로 concat
        interleaved = "".join(v + a for v, a in zip(v_labels, a_labels))
        parts.append(f"{interleaved}concat=n={n}:v=1:a=1[vcat][acat]")
        parts.append(f"[vcat]{scale_fit},fps={_fmt(fps_f)},setsar=1,format=yuv420p[vout]")
        parts.append(f"[acat]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[aout]")
    else:
        parts.append(f"{''.join(v_labels)}concat=n={n}:v=1:a=0[vcat]")
        parts.append(f"[vcat]{scale_fit},fps={_fmt(fps_f)},setsar=1,format=yuv420p[vout]")
    graph = ";".join(parts)

    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", input_path,
           "-filter_complex", graph, "-map", "[vout]"]
    if has_audio:
        cmd += ["-map", "[aout]"]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-profile:v", "high", "-r", _fmt(fps_f)]
    cmd += _audio_args(has_audio, audio_bitrate)
    cmd += ["-movflags", "+faststart", output_path]

    elapsed = _run_ffmpeg(cmd, timeout=timeout)
    _align_audio_if_needed(output_path, None, audio_bitrate, timeout)
    out = probe_video(output_path)
    av = _stream_info(output_path)

    # 구간별 출력 타임라인 정보
    timeline = []
    cur = 0.0
    for t0, t1, sp in plan:
        od = (t1 - t0) / sp
        timeline.append({"src": [t0, t1], "speed": sp, "out": [round(cur, 3), round(cur + od, 3)]})
        cur += od

    return {
        "ok": True, "fn": "speed_ramp", "item": 62,
        "input": os.path.abspath(input_path), "output": output_path,
        "params": {"at": at, "window": window, "slow": slow, "ramp": ramp,
                   "ramp_steps": ramp_steps, "size": [W, H], "fps": fps_f,
                   "crf": crf, "preset": preset},
        "plan": [{"src_t0": a, "src_t1": b, "speed": s} for a, b, s in plan],
        "timeline": timeline,
        "expected_duration_s": round(expected_duration, 3),
        "source": src, "result": out, "av": av,
        "filter_complex": graph, "cmd": cmd,
        "elapsed_s": elapsed, "bytes": os.path.getsize(output_path),
    }


# ── 63. 임팩트 셰이크 ──────────────────────────────────────────────────────
def impact_shake(input_path: str, output_path: str | None = None, *,
                 at: float | None = None,
                 frames: int = 4,
                 amplitude: float = 16.0,
                 decay: bool = True,
                 size: tuple[int, int] | None = None,
                 fps: float | None = None,
                 fit: str = "pad",
                 crf: int = 17, preset: str = "medium",
                 audio_bitrate: str = "192k",
                 timeout: int = 1200,
                 overwrite: bool = True) -> dict:
    """63. 임팩트 셰이크 — at 프레임부터 2~4프레임 crop 오프셋이 진동한 뒤 안정.

    pre-scale(여유 margin) 후 crop x/y 를 프레임별 오프셋으로 이동시켜 화면을 흔든다.
    오디오는 건드리지 않는다.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    if not (2 <= int(frames) <= 4):
        raise ValueError("frames 는 2~4 사이여야 합니다 (2~4프레임 진동).")
    if amplitude < 1:
        raise ValueError("amplitude(px)는 1 이상이어야 합니다.")
    src = probe_video(input_path)
    W, H = _resolve_size(src, size)
    fps_f = _resolve_fps(src, fps)
    n_frames = max(1, int(round(_video_dur(src) * fps_f)))
    dur = n_frames / fps_f
    if at is None:
        at = round(dur * 0.45, 3)
    s_frame = max(0, int(round(at * fps_f)))
    # 마지막 프레임을 넘지 않도록 클램프
    if s_frame > n_frames - 1:
        s_frame = max(0, n_frames - 1)

    # 진동 패턴 — 대각선 두 방향을 번갈아, 감쇠(decay)
    pat = [(1.0, -0.65), (-1.0, 0.65), (0.72, 0.38), (-0.45, -0.28)]
    offsets: list[tuple[int, int]] = []
    for k in range(int(frames)):
        f = (1.0 - 0.18 * k) if decay else 1.0
        offsets.append((int(round(pat[k][0] * amplitude * f)),
                        int(round(pat[k][1] * amplitude * f))))
    pad = max(abs(dx) for dx, _ in offsets) + 2
    pady = max(abs(dy) for _, dy in offsets) + 2
    margin = max(pad, pady)
    # pre-scale: 여유 margin 이상 확대(비율 유지, 짝수)
    sf = max((W + 2 * margin) / W, (H + 2 * margin) / H)
    sw = _even(math.ceil(W * sf))
    sh = _even(math.ceil(H * sf))
    base_x = (sw - W) // 2
    base_y = (sh - H) // 2
    # 오프셋이 crop 경계를 벗어나지 않게 클램프
    offsets = [(max(-base_x, min(base_x, dx)), max(-base_y, min(base_y, dy)))
               for dx, dy in offsets]

    def _dx_expr(idx: int) -> str:
        if idx >= len(offsets):
            return "0"
        dx, _ = offsets[idx]
        return f"if(eq(n,{s_frame + idx}),{dx},{_dx_expr(idx + 1)})"

    def _dy_expr(idx: int) -> str:
        if idx >= len(offsets):
            return "0"
        _, dy = offsets[idx]
        return f"if(eq(n,{s_frame + idx}),{dy},{_dy_expr(idx + 1)})"

    scale_fit = _fit_scale(sw, sh, src["width"], src["height"], fit)
    crop_filter = f"crop=w={W}:h={H}:x='{base_x}+{_dx_expr(0)}':y='{base_y}+{_dy_expr(0)}'"
    filters = [f"fps={_fmt(fps_f)}", scale_fit, crop_filter, "setsar=1"]
    vf = ",".join(filters)

    if output_path is None:
        output_path = _default_out(input_path, "impact_shake", W, H)
    output_path = os.path.abspath(output_path)
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", input_path,
           "-map", "0:v:0"] + (["-map", "0:a:0"] if src["has_audio"] else []) + [
        "-vf", vf,
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-r", _fmt(fps_f),
        "-frames:v", str(n_frames),
    ] + _audio_args(src["has_audio"], audio_bitrate) + [
        "-movflags", "+faststart", output_path,
    ]
    elapsed = _run_ffmpeg(cmd, timeout=timeout)
    _align_audio_if_needed(output_path, n_frames / fps_f, audio_bitrate, timeout)
    out = probe_video(output_path)
    av = _stream_info(output_path)
    return {
        "ok": True, "fn": "impact_shake", "item": 63,
        "input": os.path.abspath(input_path), "output": output_path,
        "params": {"at_s": round(at, 3), "start_frame": s_frame, "frames": int(frames),
                   "amplitude_px": amplitude, "decay": decay, "size": [W, H], "fps": fps_f,
                   "pre_scale": [sw, sh], "base_xy": [base_x, base_y],
                   "offsets": offsets, "crf": crf, "preset": preset},
        "source": src, "result": out, "av": av,
        "frames": n_frames, "filters": filters, "cmd": cmd,
        "elapsed_s": elapsed, "bytes": os.path.getsize(output_path),
    }


# ── 분할 생성 컷 연결 ──────────────────────────────────────────────────────
def probe_specs(clips: Sequence[str]) -> dict:
    """여러 클립의 스펙을 비교해 무손실 concat 가능 여부를 판정한다."""
    infos = []
    for c in clips:
        p = probe_video(c)
        # 오디오 스트림 상세
        proc = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                               "-show_streams", c], capture_output=True, text=True)
        data = json.loads(proc.stdout or "{}")
        a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
        infos.append({
            "path": os.path.abspath(c),
            "width": p["width"], "height": p["height"],
            "fps": p["fps"], "codec": p["codec"], "pix_fmt": p["pix_fmt"],
            "duration_s": p["duration_s"], "frames": p["frames"],
            "has_audio": p["has_audio"],
            "audio_codec": a.get("codec_name") if a else None,
            "audio_sample_rate": int(a["sample_rate"]) if a and a.get("sample_rate") else None,
            "audio_channels": int(a["channels"]) if a and a.get("channels") else None,
        })
    if not infos:
        return {"clips": [], "uniform": False, "lossless_ok": False, "reasons": ["클립 없음"]}
    first = infos[0]
    reasons: list[str] = []
    for i, inf in enumerate(infos[1:], 1):
        for k in ("width", "height", "codec", "pix_fmt", "has_audio",
                  "audio_codec", "audio_sample_rate", "audio_channels"):
            if inf.get(k) != first.get(k):
                reasons.append(f"clip[{i}] {k}: {inf.get(k)} != {first.get(k)}")
        if abs((inf.get("fps") or 0) - (first.get("fps") or 0)) > 0.01:
            reasons.append(f"clip[{i}] fps: {inf.get('fps')} != {first.get('fps')}")
    return {
        "clips": infos,
        "target": {k: first.get(k) for k in ("width", "height", "fps", "codec", "pix_fmt",
                                              "has_audio", "audio_codec", "audio_sample_rate",
                                              "audio_channels")},
        "uniform": len(reasons) == 0,
        "lossless_ok": len(reasons) == 0,
        "reasons": reasons,
        "total_duration_s": round(sum(x["duration_s"] for x in infos), 3),
    }


def concat_cuts(clips: Sequence[str], output_path: str, *,
                width: int | None = None, height: int | None = None,
                fps: float | None = None,
                mode: str = "uniform",
                fit: str = "pad",
                crf: int = 17, preset: str = "medium",
                audio_bitrate: str = "192k",
                audio_rate: int = 48000,
                timeout: int = 1800,
                overwrite: bool = True) -> dict:
    """분할 생성 컷 연결 — mode='lossless'(동일 스펙 -c copy) 또는 'uniform'(균일 스펙 재인코딩).

    uniform 모드는 모든 클립을 width×height·fps·H.264 high yuv420p·AAC 48k 스테레오로 맞춰
    concat 필터로 잇는다(오디오 없는 클립은 무음으로 패딩).
    """
    if not clips:
        raise ValueError("clips 가 비어 있습니다.")
    for c in clips:
        if not os.path.exists(c):
            raise FileNotFoundError(c)
    if mode not in ("uniform", "lossless"):
        raise ValueError("mode 는 'uniform' 또는 'lossless' 여야 합니다.")
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(output_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    specs = probe_specs(clips)
    used_mode = mode
    fallback_reason = None
    if mode == "lossless" and not specs["lossless_ok"]:
        fallback_reason = "스펙 불일치 → uniform 재인코딩으로 전환: " + "; ".join(specs["reasons"][:4])
        used_mode = "uniform"
    if not (width and height):
        # 첫 클립 스펙을 기준으로 통일(지정이 없으면 lossless 리포트의 params["size"]도 None이 되지 않도록 채움)
        width = width or specs["clips"][0]["width"]
        height = height or specs["clips"][0]["height"]
    if fps is None:
        fps = specs["clips"][0]["fps"] or 30.0
    fps_f = float(fps)
    W, H = (_even(width), _even(height)) if used_mode == "uniform" else (width, height)

    if used_mode == "lossless":
        # concat demuxer + -c copy (재인코딩 없음)
        import tempfile
        with tempfile.TemporaryDirectory(prefix="concat_cuts_") as td:
            lst = os.path.join(td, "list.txt")
            with open(lst, "w", encoding="utf-8") as fh:
                for c in clips:
                    esc = os.path.abspath(c).replace("'", "'\\''")
                    fh.write(f"file '{esc}'\n")
            cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y",
                   "-f", "concat", "-safe", "0", "-i", lst,
                   "-c", "copy", "-movflags", "+faststart", os.path.abspath(output_path)]
            elapsed = _run_ffmpeg(cmd, timeout=timeout)
        graph = None
    else:
        # uniform: 모든 클립을 같은 스펙으로 재인코딩 + concat 필터
        any_audio = any(c["has_audio"] for c in specs["clips"])
        parts: list[str] = []
        in_args: list[str] = []
        labels: list[str] = []
        for i, c in enumerate(clips):
            inf = specs["clips"][i]
            in_args += ["-i", c]
            # 클립마다 실제 소스 비율로 scale 옵션 계산
            sf_i = _fit_scale(W, H, inf["width"], inf["height"], fit)
            parts.append(f"[{i}:v:0]{sf_i},fps={_fmt(fps_f)},setsar=1,format=yuv420p[v{i}]")
            if any_audio:
                if inf["has_audio"]:
                    parts.append(
                        f"[{i}:a:0]aresample={audio_rate},"
                        f"aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]")
                else:
                    dur_i = max(0.04, inf["duration_s"])
                    parts.append(
                        f"anullsrc=r={audio_rate}:cl=stereo,atrim=duration={_fmt(dur_i)},"
                        f"asetpts=N/SR/TB[a{i}]")
                labels.append(f"[v{i}][a{i}]")
            else:
                labels.append(f"[v{i}]")
        n = len(clips)
        if any_audio:
            parts.append(f"{''.join(labels)}concat=n={n}:v=1:a=1[vout][aout]")
        else:
            parts.append(f"{''.join(labels)}concat=n={n}:v=1:a=0[vout]")
        graph = ";".join(parts)
        cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y"] + in_args + [
            "-filter_complex", graph, "-map", "[vout]"]
        if any_audio:
            cmd += ["-map", "[aout]"]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-profile:v", "high", "-r", _fmt(fps_f)]
        if any_audio:
            cmd += ["-c:a", "aac", "-b:a", audio_bitrate, "-ar", str(audio_rate), "-ac", "2"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart", os.path.abspath(output_path)]
        elapsed = _run_ffmpeg(cmd, timeout=timeout)

    out = probe_video(output_path)
    av = _stream_info(output_path)
    return {
        "ok": True, "fn": "concat_cuts", "group": "C",
        "inputs": [os.path.abspath(c) for c in clips],
        "output": os.path.abspath(output_path),
        "mode_requested": mode, "mode_used": used_mode, "fallback_reason": fallback_reason,
        "params": {"size": [W, H] if used_mode == "uniform" else None, "fps": fps_f,
                   "fit": fit, "crf": crf, "preset": preset},
        "specs": specs,
        "summary": {
            "clip_count": len(clips),
            "input_total_duration_s": specs["total_duration_s"],
            "output_duration_s": out["duration_s"],
            "duration_delta_s": round(out["duration_s"] - specs["total_duration_s"], 3),
            "size": [out["width"], out["height"]],
            "fps": out["fps"],
            "has_audio": out["has_audio"],
        },
        "result": out, "av": av,
        "filter_complex": graph, "cmd": cmd,
        "elapsed_s": elapsed, "bytes": os.path.getsize(output_path),
    }


# ── CLI ───────────────────────────────────────────────────────────────────
def _parse_size(s: str | None) -> tuple[int, int] | None:
    if not s:
        return None
    if "x" in s.lower():
        a, b = s.lower().split("x", 1)
        return int(a), int(b)
    raise argparse.ArgumentTypeError("--size 형식은 1080x1920 또는 720x1280")


def _fmt_result(info: dict) -> str:
    r = info["result"]
    av = info.get("av") or {}
    lines = [f"✅ [{info.get('fn')}] {info['output']}",
             f"   결과: {r['width']}×{r['height']} · {r['fps']:g}fps · {r['duration_s']:.3f}s · "
             f"{r['frames']}f · {info['bytes'] / 1e6:.2f}MB · {info['elapsed_s']}s"]
    if av.get("audio_video_delta_ms") is not None:
        lines.append(f"   A/V 차이: {av['audio_video_delta_ms']}ms "
                     f"(v={av['video_duration_s']}s / a={av['audio_duration_s']}s)")
    if info["fn"] == "speed_ramp":
        lines.append(f"   계획: {len(info['plan'])}구간 → 기대 길이 {info['expected_duration_s']}s")
    if info["fn"] == "concat_cuts":
        lines.append(f"   모드: {info['mode_used']} (요청 {info['mode_requested']}) · "
                     f"컷 {info['summary']['clip_count']}개 · 길이차 {info['summary']['duration_delta_s']}s")
        if info.get("fallback_reason"):
            lines.append("   ⚠ " + info["fallback_reason"])
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="camera_fx_kit",
        description="FFmpeg 카메라 워킹 (slow-zoom·crash-zoom·speed-ramp·impact-shake) + 분할 컷 concat")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("-i", "--input", required=True, help="입력 MP4 (또는 concat 은 여러 개)")
        p.add_argument("-o", "--out", required=True, help="출력 MP4")
        p.add_argument("--size", default=None, help="출력 크기 WxH (예: 1080x1920 · 720x1280)")
        p.add_argument("--fps", type=float, default=None)
        p.add_argument("--crf", type=int, default=17)
        p.add_argument("--preset", default="medium")
        p.add_argument("--fit", default="pad", choices=("pad", "cover"))
        p.add_argument("--json", action="store_true")

    p1 = sub.add_parser("slow-zoom", help="39. 슬로 줌인 (zoompan)")
    add_common(p1)
    p1.add_argument("--zoom", default="1.12", help="끝 배율 또는 '시작,끝'")
    p1.add_argument("--cx", type=float, default=0.5)
    p1.add_argument("--cy", type=float, default=0.5)
    p1.add_argument("--ease", default="smooth")
    p1.add_argument("--no-supersample", action="store_true")

    p2 = sub.add_parser("crash-zoom", help="40·41. 크래시 줌")
    add_common(p2)
    p2.add_argument("--at", type=float, default=None)
    p2.add_argument("--ramp", type=float, default=0.24)
    p2.add_argument("--zoom", type=float, default=1.8)
    p2.add_argument("--start-zoom", type=float, default=1.0)
    p2.add_argument("--cx", type=float, default=0.5)
    p2.add_argument("--cy", type=float, default=0.5)
    p2.add_argument("--ease", default="ease_out")
    p2.add_argument("--no-hold", action="store_true")
    p2.add_argument("--no-supersample", action="store_true")

    p3 = sub.add_parser("speed-ramp", help="62. 스피드 램프 (setpts+atempo)")
    add_common(p3)
    p3.add_argument("--at", type=float, default=None)
    p3.add_argument("--window", type=float, default=0.6)
    p3.add_argument("--slow", type=float, default=0.30)
    p3.add_argument("--ramp", type=float, default=0.12)
    p3.add_argument("--ramp-steps", type=int, default=2)

    p4 = sub.add_parser("impact-shake", help="63. 임팩트 셰이크 (crop 오프셋 2~4프레임)")
    add_common(p4)
    p4.add_argument("--at", type=float, default=None)
    p4.add_argument("--frames", type=int, default=4)
    p4.add_argument("--amplitude", type=float, default=16.0)
    p4.add_argument("--no-decay", action="store_true")

    p5 = sub.add_parser("concat", help="분할 컷 연결 (lossless/uniform)")
    p5.add_argument("-i", "--input", nargs="+", required=True, help="연결할 클립들")
    p5.add_argument("-o", "--out", required=True)
    p5.add_argument("--mode", default="uniform", choices=("uniform", "lossless"))
    p5.add_argument("--size", default=None, help="uniform 출력 크기 WxH")
    p5.add_argument("--fps", type=float, default=None)
    p5.add_argument("--crf", type=int, default=17)
    p5.add_argument("--preset", default="medium")
    p5.add_argument("--fit", default="pad", choices=("pad", "cover"))
    p5.add_argument("--json", action="store_true")

    a = ap.parse_args(list(argv) if argv is not None else None)
    size = _parse_size(a.size)
    if a.cmd == "slow-zoom":
        z = a.zoom
        if isinstance(z, str) and "," in z:
            z = tuple(float(x) for x in z.split(","))
        else:
            z = float(z)
        info = slow_zoom_in(a.input, a.out, zoom=z, size=size, fps=a.fps,
                            cx=a.cx, cy=a.cy, ease=a.ease, fit=a.fit,
                            supersample=not a.no_supersample,
                            crf=a.crf, preset=a.preset)
    elif a.cmd == "crash-zoom":
        info = crash_zoom(a.input, a.out, at=a.at, ramp=a.ramp, zoom=a.zoom,
                          start_zoom=a.start_zoom, hold=not a.no_hold,
                          size=size, fps=a.fps, cx=a.cx, cy=a.cy, ease=a.ease, fit=a.fit,
                          supersample=not a.no_supersample, crf=a.crf, preset=a.preset)
    elif a.cmd == "speed-ramp":
        info = speed_ramp(a.input, a.out, at=a.at, window=a.window, slow=a.slow,
                          ramp=a.ramp, ramp_steps=a.ramp_steps, size=size, fps=a.fps,
                          fit=a.fit, crf=a.crf, preset=a.preset)
    elif a.cmd == "impact-shake":
        info = impact_shake(a.input, a.out, at=a.at, frames=a.frames, amplitude=a.amplitude,
                            decay=not a.no_decay, size=size, fps=a.fps, fit=a.fit,
                            crf=a.crf, preset=a.preset)
    elif a.cmd == "concat":
        info = concat_cuts(a.input, a.out, width=size[0] if size else None,
                           height=size[1] if size else None, fps=a.fps, mode=a.mode,
                           fit=a.fit, crf=a.crf, preset=a.preset)
    else:  # pragma: no cover
        ap.error("알 수 없는 명령")
        return 2
    if a.json:
        print(json.dumps(info, ensure_ascii=False, indent=2, default=str))
    else:
        print(_fmt_result(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
