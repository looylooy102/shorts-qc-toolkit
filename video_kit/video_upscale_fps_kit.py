"""video_upscale_fps_kit — AI 영상 원본(720p 24fps 등) → 1080p 고화질 업스케일 + 프레임 보간(48/60fps) + 0.5초 눈검수 시트.

AI 동영상 생성 원본은 보통 1280x720 · 24fps다. 이 모듈은 한 번의 FFmpeg 패스로

  1) ``scale=1920:1080:flags=lanczos``  — Lanczos 고화질 업스케일
  2) ``unsharp=5:5:<amount>``           — 미세 선명도 보정(과도한 샤프닝/링잉 방지)
  3) ``minterpolate=fps=<fps>:mci...``  — 모션 보간 프레임 보간
       · ``dialogue`` / ``normal`` : 48fps
       · ``action``                : 60fps
       · ``container_fps=60``      : 모드와 무관하게 컨테이너 호환 60fps로 통일

을 적용하고, 결과 영상에서 **0.5초 간격** 프레임을 뽑아 타임코드 라벨을 박은
``audit_sheet_{name}.png`` 를 Pillow로 자동 생성한다.
검수 시트로 손가락·무기 방향 역전, 관절 꺾임, 모핑 뭉개짐을 한눈에 확인할 수 있다.

```python
from video_kit import video_upscale_fps_kit as vf

info = vf.upscale_clip(
    "in.mp4",
    "out/clip_1080p60.mp4",
    mode="action",              # dialogue/normal=48fps, action=60fps
)
print(info["output"], info["fps"], info["audit_sheet"]["path"])
```

CLI
```bash
python3 -m video_kit.video_upscale_fps_kit -i in.mp4 --mode action -o out.mp4
python3 -m video_kit.video_upscale_fps_kit -i in.mp4 --mode dialogue --container-fps 60 -o out.mp4
python3 -m video_kit.video_upscale_fps_kit --demo -i in.mp4 -o out.mp4   # 샘플 클립으로 1080p60 + 검수 시트
```
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont

__all__ = [
    "DEFAULT_WIDTH", "DEFAULT_HEIGHT", "DEFAULT_UNSHARP", "MODE_FPS", "MODES",
    "probe_video", "build_filters", "upscale_clip", "extract_audit_sheet",
    "find_test_clip", "demo",
]

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_UNSHARP = 0.6
MODE_FPS: dict[str, int] = {"dialogue": 48, "normal": 48, "action": 60}
MODES = tuple(MODE_FPS.keys())

_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(_HERE, "out")
# 데모(--demo)용 샘플 클립: VIDEO_KIT_SAMPLE_DIR(또는 기본 out/) 안 첫 mp4
_SAMPLE_DIR = os.environ.get("VIDEO_KIT_SAMPLE_DIR", _OUT)

# --------------------------------------------------------------------------
# 한글 폰트 (VIDEO_KIT_FONT 환경변수로 직접 지정 가능)
# --------------------------------------------------------------------------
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


def _font_path(weight: str = "bold") -> str:
    for p in _FONT_SEARCH.get(weight, _FONT_SEARCH["bold"]):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("한글 폰트를 찾지 못했습니다: " + str(_FONT_SEARCH))


def _font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(_font_path(weight), size)


# --------------------------------------------------------------------------
# ffprobe / ffmpeg
# --------------------------------------------------------------------------
def _parse_rate(s: str | None) -> float:
    if not s:
        return 0.0
    if "/" in s:
        num, den = s.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d else 0.0
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def probe_video(path: str) -> dict:
    """ffprobe로 영상 스트림 메타(해상도·fps·프레임 수·길이·오디오 유무)를 읽는다."""
    cmd = ["ffprobe", "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", path]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise ValueError(f"영상 스트림이 없습니다: {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or v.get("duration") or 0.0)
    try:
        stream_duration = float(v.get("duration") or duration)
    except (TypeError, ValueError):
        stream_duration = duration
    fps = _parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate"))
    nb = v.get("nb_frames")
    try:
        frames = int(nb) if nb not in (None, "N/A") else int(round(duration * fps))
    except (TypeError, ValueError):
        frames = int(round(duration * fps))
    return {
        "path": path,
        "width": int(v.get("width") or 0),
        "height": int(v.get("height") or 0),
        "fps": round(fps, 3),
        "fps_raw": v.get("avg_frame_rate") or v.get("r_frame_rate"),
        "duration_s": round(duration, 3),
        "stream_duration_s": round(stream_duration, 3),
        "frames": frames,
        "codec": v.get("codec_name"),
        "pix_fmt": v.get("pix_fmt"),
        "has_audio": bool(has_audio),
        "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
    }


def _resolve_fps(mode: str, container_fps: int | None) -> tuple[int, int | None]:
    """(실제 보간 fps, 모드 기본 fps) 반환. container_fps가 있으면 우선."""
    if mode not in MODE_FPS:
        raise ValueError(f"알 수 없는 모드: {mode!r} (허용: {', '.join(MODES)})")
    mode_fps = MODE_FPS[mode]
    if container_fps is not None:
        cf = int(container_fps)
        if cf < 1 or cf > 240:
            raise ValueError(f"container_fps 범위 오류: {container_fps}")
        return cf, mode_fps
    return mode_fps, mode_fps


def build_filters(src_w: int, src_h: int, target_fps: int, sharp_amount: float = DEFAULT_UNSHARP,
                  width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT,
                  pad_tail_frames: int = 0) -> list[str]:
    """업스케일 → 미세 unsharp → minterpolate (+ 꼬리 프레임 복원 tpad) 필터 목록."""
    aspect_ok = src_h > 0 and abs((src_w / src_h) - (width / height)) < 0.01
    if aspect_ok:
        scale = f"scale={width}:{height}:flags=lanczos"
    else:
        # 16:9가 아닌 원본은 비율 유지 + 검은 패딩으로 1920x1080 규격에 맞춘다.
        scale = (f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=decrease,"
                 f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black")
    filters = [scale]
    if sharp_amount and sharp_amount > 0:
        filters.append(f"unsharp=5:5:{float(sharp_amount):.3f}:5:5:0.0")
    filters.append(
        f"minterpolate=fps={int(target_fps)}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:"
        f"me=epzs:vsbmc=1:scd=fdiff:scd_threshold=10"
    )
    if pad_tail_frames and pad_tail_frames > 0:
        # minterpolate는 마지막 입력 프레임 이후 구간을 만들지 못해 2/src_fps - 1/target_fps 만큼
        # 짧아진다(24→60: 0.067s=4프레임). 마지막 프레임 복제로 원본 길이를 맞추고,
        # tpad가 남기는 PTS 간격은 setpts=N/(fps*TB)로 균일하게 다시 매긴다.
        filters.append(f"tpad=stop_mode=clone:stop={int(pad_tail_frames)}")
        filters.append(f"setpts=N/({int(target_fps)}*TB)")
    return filters


# --------------------------------------------------------------------------
# 업스케일 + 프레임 보간
# --------------------------------------------------------------------------
def upscale_clip(input_path: str,
                 output_path: str | None = None,
                 *,
                 mode: str = "normal",
                 container_fps: int | None = None,
                 width: int = DEFAULT_WIDTH,
                 height: int = DEFAULT_HEIGHT,
                 sharp_amount: float = DEFAULT_UNSHARP,
                 crf: int = 17,
                 preset: str = "medium",
                 audio_bitrate: str = "192k",
                 audit_sheet: bool = True,
                 audit_interval: float = 0.5,
                 audit_out: str | None = None,
                 name: str | None = None,
                 timeout: int = 1800,
                 overwrite: bool = True) -> dict:
    """AI 영상 원본을 1080p로 업스케일하고 모드별 fps로 프레임 보간 후 검수 시트를 만든다.

    mode:
      - ``dialogue`` / ``normal`` : 48fps
      - ``action``                : 60fps
    container_fps:
      지정 시(예: 60) 모드와 무관하게 출력 컨테이너를 해당 fps로 통일한다(편집/이어붙이기 호환).
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    target_fps, mode_fps = _resolve_fps(mode, container_fps)
    src = probe_video(input_path)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    name = name or stem
    if output_path is None:
        output_path = os.path.join(os.path.dirname(os.path.abspath(input_path)),
                                   f"{stem}_{width}x{height}_{target_fps}fps.mp4")
    output_path = os.path.abspath(output_path)
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    pad_tail_frames = 0
    if src["fps"] > 0 and target_fps > src["fps"] + 0.01:
        pad_tail_frames = int(round(max(0.0, 2.0 / src["fps"] - 1.0 / target_fps) * target_fps))
    filters = build_filters(src["width"], src["height"], target_fps, sharp_amount, width, height,
                            pad_tail_frames=pad_tail_frames)
    cmd = [
        "ffmpeg", "-hide_banner", "-v", "error", "-y",
        "-i", input_path,
        "-vf", ",".join(filters),
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-profile:v", "high",
        "-fps_mode", "cfr", "-r", str(target_fps),
        "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000",
        "-movflags", "+faststart",
        output_path,
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    elapsed = round(time.time() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 업스케일 실패: {proc.stderr[-1200:]}")
    out = probe_video(output_path)
    if out["width"] != width or out["height"] != height:
        raise RuntimeError(f"출력 해상도 불일치: {out['width']}x{out['height']} != {width}x{height}")
    if abs(out["fps"] - target_fps) > 0.35:
        raise RuntimeError(f"출력 fps 불일치: {out['fps']} != {target_fps}")

    info: dict = {
        "ok": True,
        "input": os.path.abspath(input_path),
        "output": output_path,
        "name": name,
        "mode": mode,
        "mode_fps": mode_fps,
        "fps": target_fps,
        "container_fps": int(container_fps) if container_fps is not None else None,
        "size": [out["width"], out["height"]],
        "source": src,
        "result": out,
        "filters": filters,
        "pad_tail_frames": pad_tail_frames,
        "sharp_amount": float(sharp_amount),
        "crf": int(crf),
        "preset": preset,
        "elapsed_s": elapsed,
        "bytes": os.path.getsize(output_path),
        "cmd": cmd,
    }
    if audit_sheet:
        sheet_path = audit_out or os.path.join(os.path.dirname(output_path),
                                               f"audit_sheet_{name}.png")
        info["audit_sheet"] = extract_audit_sheet(
            output_path, sheet_path, interval=audit_interval, name=name,
            meta={"fps": out["fps"], "size": (out["width"], out["height"]),
                  "duration_s": out["duration_s"]},
        )
    else:
        info["audit_sheet"] = None
    return info


# --------------------------------------------------------------------------
# 0.5초 간격 눈검수 시트 (Pillow)
# --------------------------------------------------------------------------
def _tc(seconds: float) -> str:
    """00:00.0 형식 타임코드."""
    s = max(0.0, float(seconds))
    m = int(s // 60)
    rem = s - m * 60
    return f"{m:02d}:{rem:04.1f}"


_SHOWINFO_RE = re.compile(r"\[Parsed_showinfo[^\]]*\][^\n]*?\bn:\s*(\d+)[^\n]*?\bpts_time:\s*([0-9]+(?:\.[0-9]+)?)")


def _grab_audit_frames(video_path: str, tmpdir: str, interval: float, thumb_w: int,
                       timeout: int = 300) -> tuple[list[str], list[float]]:
    """fps=1/interval 로 프레임을 한 번에 뽑고 showinfo 타임스탬프를 파싱한다."""
    pattern = os.path.join(tmpdir, "f_%05d.png")
    vf = f"fps=1/{interval},showinfo,scale={thumb_w}:-2:flags=lanczos"
    cmd = ["ffmpeg", "-hide_banner", "-v", "info", "-y", "-i", video_path,
           "-vf", vf, "-q:v", "2", pattern]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"검수 프레임 추출 실패: {proc.stderr[-1000:]}")
    frames = sorted(os.path.join(tmpdir, f) for f in os.listdir(tmpdir)
                    if f.startswith("f_") and f.endswith(".png"))
    # showinfo의 pts_time을 프레임 순서대로 수집
    times: list[float] = []
    for line in proc.stderr.splitlines():
        m = _SHOWINFO_RE.search(line)
        if m:
            times.append(float(m.group(2)))
    if len(times) < len(frames):
        times = [i * interval for i in range(len(frames))]
    return frames, times[:len(frames)]


def extract_audit_sheet(video_path: str,
                        out_png: str | None = None,
                        *,
                        interval: float = 0.5,
                        name: str | None = None,
                        cols: int = 4,
                        thumb_w: int = 480,
                        meta: dict | None = None,
                        timeout: int = 300) -> dict:
    """영상에서 ``interval``(기본 0.5초) 간격 프레임을 뽑아 타임코드 라벨이 박힌 검수 시트 PNG 생성."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    if interval <= 0:
        raise ValueError("interval은 0보다 커야 합니다")
    probe = probe_video(video_path)
    name = name or os.path.splitext(os.path.basename(video_path))[0]
    out_png = out_png or os.path.join(os.path.dirname(os.path.abspath(video_path)),
                                      f"audit_sheet_{name}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    fps = (meta or {}).get("fps", probe["fps"])
    size = (meta or {}).get("size", (probe["width"], probe["height"]))
    dur = (meta or {}).get("duration_s", probe["duration_s"])

    with tempfile.TemporaryDirectory(prefix="audit_sheet_") as td:
        frames, times = _grab_audit_frames(video_path, td, interval, thumb_w, timeout=timeout)
        if not frames:
            raise RuntimeError(f"검수 프레임이 추출되지 않았습니다: {video_path}")

        # 썸네일 크기(모두 동일해야 함)
        first = Image.open(frames[0]).convert("RGB")
        tw, th = first.size
        n = len(frames)
        ncols = max(1, min(cols, n))
        nrows = math.ceil(n / ncols)
        pad = 24
        gap = 14
        header_h = 96
        label_h = 38
        footer_h = 34
        cell_h = th + label_h
        sheet_w = pad * 2 + ncols * tw + (ncols - 1) * gap
        sheet_h = header_h + nrows * cell_h + (nrows - 1) * gap + footer_h + pad

        bg = (10, 12, 18)
        panel = (20, 23, 32)
        border = (52, 58, 76)
        gold = (240, 190, 90)
        cyan = (110, 220, 235)
        text_col = (236, 239, 246)
        dim = (150, 157, 172)

        sheet = Image.new("RGB", (sheet_w, sheet_h), bg)
        d = ImageDraw.Draw(sheet)
        # 헤더
        f_title = _font("bold", 32)
        f_meta = _font("medium", 20)
        f_tc = _font("bold", 21)
        f_small = _font("medium", 15)
        f_note = _font("medium", 16)

        d.text((pad, 20), f"눈검수 시트 · {name}", font=f_title, fill=text_col)
        meta_txt = f"{size[0]}×{size[1]} · {fps:g}fps · {dur:.2f}s · {interval:g}s 간격 · {n}컷"
        mw = d.textlength(meta_txt, font=f_meta)
        d.text((sheet_w - pad - mw, 30), meta_txt, font=f_meta, fill=cyan)
        d.line([(pad, header_h - 10), (sheet_w - pad, header_h - 10)], fill=(70, 62, 40), width=2)
        d.line([(pad, header_h - 10), (pad + 240, header_h - 10)], fill=gold, width=2)

        for i, (fp, t) in enumerate(zip(frames, times)):
            r, c = divmod(i, ncols)
            x = pad + c * (tw + gap)
            y = header_h + r * (cell_h + gap)
            try:
                im = Image.open(fp).convert("RGB")
                if im.size != (tw, th):
                    im = im.resize((tw, th), Image.LANCZOS)
            except Exception:
                im = Image.new("RGB", (tw, th), panel)
            sheet.paste(im, (x, y))
            # 외곽 프레임 + 라벨 바
            d.rectangle([x - 1, y - 1, x + tw, y + th], outline=border, width=1)
            d.rectangle([x, y + th, x + tw, y + th + label_h], fill=panel)
            d.line([(x, y + th), (x + tw, y + th)], fill=(64, 70, 92), width=1)
            d.text((x + 10, y + th + 7), _tc(t), font=f_tc, fill=gold)
            info_txt = f"{i + 1:02d}/{n:02d} · t={t:.2f}s"
            iw = d.textlength(info_txt, font=f_small)
            d.text((x + tw - iw - 10, y + th + 11), info_txt, font=f_small, fill=dim)
            # 좌상단 타임코드 배지(썸네일 위)
            badge = _tc(t)
            bw = d.textlength(badge, font=f_small) + 16
            d.rectangle([x + 8, y + 8, x + 8 + bw, y + 8 + 24], fill=(0, 0, 0))
            d.text((x + 16, y + 11), badge, font=f_small, fill=(255, 255, 255))

        note = ("※ 0.5초 간격 프레임 — 손가락/무기 방향 역전, 관절 꺾임, 모핑 뭉개짐을 눈으로 확인하세요. "
                "(각 컷 좌하단 = 실제 추출 타임코드)")
        d.text((pad, sheet_h - footer_h + 2), note, font=f_note, fill=dim)

        sheet.save(out_png, compress_level=6)

    return {
        "path": out_png,
        "name": name,
        "interval_s": interval,
        "frames": n,
        "times_s": [round(t, 3) for t in times],
        "grid": [ncols, nrows],
        "thumb_size": [tw, th],
        "sheet_size": [sheet_w, sheet_h],
        "bytes": os.path.getsize(out_png),
    }


# --------------------------------------------------------------------------
# 테스트 데모
# --------------------------------------------------------------------------
def find_test_clip() -> str:
    """VIDEO_KIT_SAMPLE_DIR(기본 out/) 안의 mp4 1개를 데모용 샘플로 고른다."""
    if os.path.isdir(_SAMPLE_DIR):
        names = sorted(f for f in os.listdir(_SAMPLE_DIR) if f.lower().endswith(".mp4"))
        if names:
            return os.path.join(_SAMPLE_DIR, names[0])
    raise FileNotFoundError(
        f"샘플 클립이 없습니다: {_SAMPLE_DIR} — -i 로 입력 영상 경로를 지정하거나 VIDEO_KIT_SAMPLE_DIR 를 설정하세요."
    )


def demo(input_path: str | None = None, out_dir: str | None = None,
         out_mp4: str | None = None) -> dict:
    """샘플 클립 1개를 1920x1080 60fps(action)로 변환 + 0.5초 검수 시트 생성."""
    clip = input_path or find_test_clip()
    stem = os.path.splitext(os.path.basename(clip))[0]
    if out_mp4:
        out_mp4 = os.path.abspath(out_mp4)
        out_dir = os.path.dirname(out_mp4)
    else:
        out_dir = os.path.abspath(out_dir or _OUT)
        out_mp4 = os.path.join(out_dir, f"upscale_test_{stem}_1080p60.mp4")
    audit_png = os.path.join(out_dir, f"audit_sheet_{stem}.png")
    return upscale_clip(
        clip, out_mp4, mode="action", container_fps=60,
        sharp_amount=DEFAULT_UNSHARP, crf=17, preset="medium",
        audit_sheet=True, audit_interval=0.5, audit_out=audit_png, name=stem,
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _fmt_report(info: dict) -> str:
    src = info["source"]
    res = info["result"]
    sheet = info.get("audit_sheet")
    lines = [
        f"✅ {info['output']}",
        f"   원본: {src['width']}×{src['height']} · {src['fps']:g}fps · {src['duration_s']:.2f}s · {src['frames']}f",
        f"   결과: {res['width']}×{res['height']} · {res['fps']:g}fps · {res['duration_s']:.2f}s · "
        f"{res['frames']}f · {info['bytes']/1024/1024:.2f}MB",
        f"   모드: {info['mode']} (모드 fps {info['mode_fps']}) → {info['fps']}fps"
        + (f" · container_fps={info['container_fps']}" if info["container_fps"] is not None else ""),
        f"   필터: {' | '.join(info['filters'])}",
        f"   소요: {info['elapsed_s']}s",
    ]
    if sheet:
        lines.append(
            f"   🖼 검수 시트: {sheet['path']} ({sheet['sheet_size'][0]}×{sheet['sheet_size'][1]} · "
            f"{sheet['frames']}컷 · {sheet['interval_s']}s 간격 · {sheet['bytes']/1024:.0f}KB)"
        )
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="video_upscale_fps_kit",
        description="AI 영상 720p24 → 1080p 업스케일 + 48/60fps 프레임 보간 + 0.5초 눈검수 시트",
    )
    ap.add_argument("-i", "--input", help="입력 영상 경로")
    ap.add_argument("-o", "--out", help="출력 MP4 경로")
    ap.add_argument("--mode", default="normal", choices=MODES,
                    help="dialogue/normal=48fps, action=60fps")
    ap.add_argument("--container-fps", type=int, default=None,
                    help="컨테이너 호환용 fps 통일(예: 60) — 지정 시 모드보다 우선")
    ap.add_argument("--sharp", type=float, default=DEFAULT_UNSHARP, help="unsharp luma 세기(기본 0.6)")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--audit-interval", type=float, default=0.5)
    ap.add_argument("--audit-out", default=None, help="검수 시트 PNG 경로")
    ap.add_argument("--no-audit", action="store_true", help="검수 시트 생성 생략")
    ap.add_argument("--demo", action="store_true",
                    help="샘플 클립 1개로 1080p 60fps + 검수 시트 테스트")
    ap.add_argument("--json", action="store_true", help="결과 JSON 출력")
    a = ap.parse_args(list(argv) if argv is not None else None)

    if a.demo:
        info = demo(input_path=a.input, out_mp4=a.out)
    else:
        if not a.input:
            ap.error("--input 이 필요합니다 (또는 --demo)")
        info = upscale_clip(
            a.input, a.out, mode=a.mode, container_fps=a.container_fps,
            sharp_amount=a.sharp, crf=a.crf, preset=a.preset,
            audit_sheet=not a.no_audit, audit_interval=a.audit_interval,
            audit_out=a.audit_out,
        )
    if a.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(_fmt_report(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
