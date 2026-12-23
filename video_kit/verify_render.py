"""verify_render — 렌더 결과 ffprobe 메타 점검 · 평균 밝기(Luma) 프로브 분리 유틸.

`k_chapter_assembler`/`qc_audit_kit` 안에 섞여 있던 영상 메타 확인과
프레임 평균 밝기 검증을 독립 유틸로 분리했다.

  * ``probe_video_meta(video_path)`` — ffprobe 로 스트림·포맷 메타 전체(JSON) 조회
  * ``check_frame_luma_range(img, min_mean=8.0, max_mean=245.0)`` — 한 프레임의 평균 밝기(L)가
    새까만/과노출 범위인지 판정
  * ``probe_video_luma(video_path, ...)`` — 영상에서 대표 프레임을 뽑아 위 검사를 일괄 수행

적용 체크리스트(챕터 1개 기준)
  1) 렌더 시간
  2) 자막 충돌 프레임 수
  3) whip_pan 전환 경계의 검은 띠 유무
  4) 최종 영상의 평균 밝기 범위(ok: True)
"""
from __future__ import annotations

import json
import subprocess
from typing import Sequence

import numpy as np
from PIL import Image

__all__ = ["probe_video_meta", "check_frame_luma_range", "probe_video_luma"]


def probe_video_meta(video_path: str) -> dict:
    """ffprobe 로 영상의 스트림·포맷 메타를 JSON dict 로 돌려준다."""
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def check_frame_luma_range(img: Image.Image, min_mean: float = 8.0,
                           max_mean: float = 245.0) -> dict:
    """프레임 평균 밝기(Luma, 0~255)를 재어 검은 화면/과노출 여부를 판정한다."""
    luma = np.asarray(img.convert("L"), dtype=np.float32)
    mean_val = float(np.mean(luma))
    return {
        "mean_luma": round(mean_val, 2),
        "is_black": bool(mean_val < min_mean),
        "is_blown_out": bool(mean_val > max_mean),
        "ok": bool(min_mean <= mean_val <= max_mean),
    }


def probe_video_luma(video_path: str, times: Sequence[float] | None = None,
                     *, width: int = 160, min_mean: float = 8.0, max_mean: float = 245.0,
                     timeout: int = 120) -> dict:
    """영상 대표 프레임들(기본: 10% · 50% · 90% 지점)의 평균 밝기 범위를 일괄 점검한다."""
    meta = probe_video_meta(video_path)
    vstreams = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"]
    if not vstreams:
        raise ValueError(f"비디오 스트림이 없습니다: {video_path}")
    stream = vstreams[0]
    sw, sh = int(stream.get("width") or 0), int(stream.get("height") or 0)
    if sw <= 0 or sh <= 0:
        raise ValueError(f"해상도 정보 오류: {stream}")
    duration = float((meta.get("format") or {}).get("duration") or 0.0)

    if times is None:
        times = [duration * 0.1, duration * 0.5, duration * 0.9] if duration > 0 else [0.0]

    gh = max(2, int(round(sh * width / sw / 2.0)) * 2)
    rows = []
    for t in times:
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{max(0.0, float(t)):.3f}", "-i", video_path,
            "-frames:v", "1", "-vf", f"scale={width}:{gh}:flags=area",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(f"프레임 추출 실패 @ {t}s: {res.stderr.decode('utf-8', 'ignore')[-300:]}")
        arr = np.frombuffer(res.stdout[: width * gh], dtype=np.uint8).reshape(gh, width)
        r = check_frame_luma_range(Image.fromarray(arr, "L"), min_mean=min_mean, max_mean=max_mean)
        r["time_s"] = round(float(t), 3)
        rows.append(r)

    return {
        "video": video_path,
        "width": sw, "height": sh, "duration_s": round(duration, 3),
        "frames": rows,
        "ok": all(r["ok"] for r in rows) if rows else False,
    }
