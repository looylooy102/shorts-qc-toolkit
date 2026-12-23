"""whisperx_align_kit — WhisperX 단어 단위 자막 정렬 래퍼 (+ faster-whisper 경량 폴백).

영상·오디오에서 **단어 단위 타임스탐프**(시작·끝초)를 뽑아 JSON · SRT · ASS 자막으로 저장한다.
자막 싱크가 0.1초도 밀리지 않게 하는 용도(쇼트폼·장편 자막 등).

  · 백엔드 우선순위(backend="auto"):
      1) whisperx      — 설치돼 있고 torch 가 있으면 사용 (wav2vec2 강제 정렬, 단어 점수 포함)
      2) faster-whisper — 미설치 환경 폴백(CPU int8, word_timestamps=True)
  · whisperx/torch 가 없는 환경에서도 그대로 동작한다. whisperx 설치는
      `whisperx_install.sh`(격리 venv + CPU 전용 torch, `--check`/`--install`) 또는
      `whisperx_colab_guide.md`(무료 Colab GPU T4) 를 참고한다.
      설치 전 `--env` / `--install-check` 로 환경을 먼저 점검하는 것을 권장한다.

import API
    from video_kit import whisperx_align_kit as wx

    rep = wx.align_media("audio.wav", language="ko", out_dir="out")   # → words.json / .srt / .ass
    print(rep["backend"], len(rep["words"]), rep["cues"][0])

CLI
    python3 -m video_kit.whisperx_align_kit -i video.mp4 --language ko --out-dir out
    python3 -m video_kit.whisperx_align_kit -i audio.wav --model small --srt-mode both --formats json srt ass
    python3 -m video_kit.whisperx_align_kit --install-check
    python3 -m video_kit.whisperx_align_kit --install --dry-run
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Iterable

try:  # 패키지로 실행 / 직접 실행 모두 지원
    from .video_upscale_fps_kit import probe_video
except Exception:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from video_upscale_fps_kit import probe_video

__all__ = [
    "DEFAULTS", "env_report", "detect_backend", "load_audio_16k", "build_cues",
    "srt_timestamp", "ass_timestamp", "write_srt", "write_ass", "align_media", "main",
]

DEFAULTS: dict[str, Any] = {
    "backend": "auto",          # auto | whisperx | faster-whisper
    "model": "small",           # faster-whisper: tiny/base/small/medium/large-v3 | 모델 경로
    "language": "ko",           # "auto" 면 자동 감지
    "device": "auto",           # auto | cpu | cuda
    "compute_type": "int8",     # faster-whisper CPU: int8, GPU: float16
    "beam_size": 5,
    "vad_filter": False,
    "formats": ["json", "srt", "ass"],
    "srt_mode": "cue",          # cue(구문 단위) | word(단어 단위) | both
    "max_chars": 18,            # 한 자막 줄 최대 글자(한글 기준)
    "max_duration": 3.0,        # 한 자막 최대 길이(초)
    "max_gap": 0.6,             # 단어 사이 침묵이 이보다 길면 자막 분리(초)
    "min_duration": 0.35,       # 자막 최소 길이(초) — 너무 짧으면 뒤 단어와 병합
    "initial_prompt": None,
    "ass_font": "Noto Sans KR",
    "ass_fontsize": 64,
    "ass_playres": (1080, 1920),
    "ass_margin_v": 220,
    "ass_outline": 4.0,
}

_HERE = os.path.dirname(os.path.abspath(__file__))
_INSTALL_SH = os.path.join(_HERE, "whisperx_install.sh")


# ── 환경 ───────────────────────────────────────────────────────────────────
def _meminfo() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts and parts[0].replace(".", "", 1).isdigit():
                        out[k] = float(parts[0]) / 1024.0 / 1024.0  # GiB
    except Exception:
        pass
    return out


def _disk_free_gb(path: str) -> float | None:
    try:
        st = os.statvfs(path)
        return round(st.f_bavail * st.f_frsize / 1e9, 1)
    except Exception:
        return None


def _pkg_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return None


def _nvidia_gpu() -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return (r.stdout or "").strip() or None
    except Exception:
        return None


def env_report() -> dict[str, Any]:
    """whisperx 설치/실행 안전성 판단용 환경 점검."""
    mem = _meminfo()
    ram_gb = round(mem.get("MemTotal", 0.0), 1)
    avail_gb = round(mem.get("MemAvailable", 0.0), 1)
    gpu = _nvidia_gpu()
    torch_v = _pkg_version("torch")
    whisperx_v = _pkg_version("whisperx")
    fw_v = _pkg_version("faster_whisper")
    tmp_free = _disk_free_gb("/tmp") or 0.0
    ws_free = _disk_free_gb(os.getcwd())
    safe_install = bool(torch_v and whisperx_v)
    # 설치 판단: GPU 없이 RAM 8GB 미만이면 무거운 torch/whisperx 를 본 환경에 설치하지 말 것
    risky: list[str] = []
    if not gpu:
        risky.append("GPU 없음(CPU-only) — whisperx 정렬은 GPU 권장")
    if ram_gb and ram_gb < 8:
        risky.append(f"RAM {ram_gb}GB (<8GB) — torch+whisper 모델 동시 상주에 빠듯")
    if tmp_free < 10:
        risky.append(f"/tmp 여유 {tmp_free}GB — pip 다운로드(torch 휠 ~0.9GB+)에 부족")
    hf_models = []
    try:
        hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        hub = os.path.join(hf_home, "hub")
        if os.path.isdir(hub):
            hf_models = sorted(n.replace("models--", "").replace("--", "/") for n in os.listdir(hub) if n.startswith("models--"))
    except Exception:
        pass
    return {
        "cpu_count": os.cpu_count(),
        "ram_total_gb": ram_gb,
        "ram_available_gb": avail_gb,
        "workspace_free_gb": ws_free,
        "tmp_free_gb": tmp_free,
        "gpu": gpu,
        "torch": torch_v,
        "whisperx": whisperx_v,
        "faster_whisper": fw_v,
        "hf_cached_models": hf_models,
        "safe_to_install_here": bool(safe_install),
        "install_risks": risky,
        "recommendation": ("whisperx 사용 가능" if whisperx_v else
                           ("설치 과도 → faster-whisper 폴백 사용 · whisperx 는 Colab GPU 또는 whisperx_install.sh(격리 venv) 권장"
                            if risky else "whisperx_install.sh 로 설치 가능")),
    }


def detect_backend(backend: str = "auto") -> tuple[str, str | None]:
    """(실제 사용할 백엔드, whisperx 불가 사유) 반환."""
    if backend == "whisperx":
        try:
            import whisperx  # noqa: F401
            return "whisperx", None
        except Exception as e:
            raise RuntimeError(f"whisperx 백엔드를 요청했지만 import 불가: {e!r}. `whisperx_install.sh --install` 또는 Colab 가이드 참고.") from e
    if backend == "faster-whisper":
        try:
            import faster_whisper  # noqa: F401
            return "faster-whisper", None
        except Exception as e:
            raise RuntimeError(f"faster-whisper import 불가: {e!r}") from e
    # auto
    reason = None
    try:
        import whisperx  # noqa: F401
        import torch  # noqa: F401
        return "whisperx", None
    except Exception as e:
        reason = f"whisperx 미설치/import 불가 ({type(e).__name__}: {e})"
    try:
        import faster_whisper  # noqa: F401
        return "faster-whisper", reason
    except Exception as e:
        raise RuntimeError("whisperx·faster-whisper 모두 사용할 수 없습니다. `pip install faster-whisper` 또는 Colab 가이드 참고.") from e


# ── 오디오 디코드 ──────────────────────────────────────────────────────────
def load_audio_16k(path: str, sr: int = 16000):
    """ffmpeg 로 16kHz 모노 float32 PCM 디코드 → numpy 배열.

    faster-whisper 내장 디코더(av)는 설치된 av 버전과 충돌할 수 있어 ffmpeg 로 직접 디코드한다.
    """
    import numpy as np

    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    buf = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(buf, np.float32).copy()


# ── 자막 타이밍/포맷 ───────────────────────────────────────────────────────
def srt_timestamp(t: float) -> str:
    t = max(0.0, float(t))
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ass_timestamp(t: float) -> str:
    t = max(0.0, float(t))
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def join_words(words: list[dict[str, Any]]) -> str:
    """단어 토큰을 자연스러운 한 줄 텍스트로 결합(한국어 띄어쓰기 보정)."""
    out = ""
    for w in words:
        t = str(w.get("word", ""))
        if not t:
            continue
        if out and not t.startswith((" ", ",", ".", "!", "?", "…", "'", "’", "”", ")", "]", "%", "·")):
            out += " "
        out += t
    return re.sub(r"\s+", " ", out).strip()


def build_cues(words: list[dict[str, Any]], max_chars: int = 18, max_duration: float = 3.0,
               max_gap: float = 0.6, min_duration: float = 0.35) -> list[dict[str, Any]]:
    """단어 타임스탬프 → 읽기 좋은 자막 구문(cue) 목록."""
    cues: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def _flush():
        nonlocal cur
        if not cur:
            return
        text = join_words(cur)
        start = float(cur[0]["start"])
        end = float(cur[-1]["end"])
        if end - start < min_duration:
            end = start + min_duration
        cues.append({
            "index": len(cues) + 1,
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
            "words": [{"word": str(w.get("word", "")).strip(), "start": round(float(w["start"]), 3),
                       "end": round(float(w["end"]), 3)} for w in cur],
        })
        cur = []

    for w in words:
        ws = float(w["start"])
        we = float(w["end"])
        text = str(w.get("word", "")).strip()
        if not text:
            continue
        if cur:
            cur_text = join_words(cur)
            prev_end = float(cur[-1]["end"])
            gap = ws - prev_end
            ends_sentence = cur_text.endswith((".", "?", "!", "。")) or bool(re.search(r"[.?!]$", str(cur[-1].get("word", "")).strip()))
            too_long = len(cur_text) + (1 if " " not in str(w.get("word", "")) and cur_text else 0) + len(text) > max_chars
            too_long_time = (we - float(cur[0]["start"])) > max_duration
            if gap > max_gap or ends_sentence or too_long or too_long_time:
                _flush()
        cur.append(w)
    _flush()
    # 인덱스 재정렬 & 자막 겹침 방지(다음 자막 시작보다 끝이 늦으면 잘라냄)
    for i, c in enumerate(cues):
        c["index"] = i + 1
        if i + 1 < len(cues) and c["end"] > cues[i + 1]["start"]:
            c["end"] = max(c["start"] + 0.05, cues[i + 1]["start"] - 0.001)
        c["end"] = max(c["end"], round(c["start"] + 0.05, 3))
    return cues


def write_srt(entries: list[dict[str, Any]], path: str) -> str:
    """entries: [{start,end,text}] → SRT 파일."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, e in enumerate(entries, start=1):
            f.write(f"{i}\n{srt_timestamp(e['start'])} --> {srt_timestamp(e['end'])}\n{e['text']}\n\n")
    return path


def _ass_escape(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\n", "\\N")


def write_ass(entries: list[dict[str, Any]], path: str, font: str = "Noto Sans KR", fontsize: int = 64,
              playres: tuple[int, int] = (1080, 1920), margin_v: int = 220, outline: float = 4.0) -> str:
    """entries: [{start,end,text}] → ASS 자막(숏폼 9:16 기본 스타일)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    w, h = int(playres[0]), int(playres[1])
    margin_lr = int(round(w * 0.065))
    header = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {w}\nPlayResY: {h}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font},{int(fontsize)},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,"
        f"{outline:g},1.0,2,{margin_lr},{margin_lr},{int(margin_v)},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = []
    for e in entries:
        lines.append(f"Dialogue: 0,{ass_timestamp(e['start'])},{ass_timestamp(e['end'])},Default,,0,0,0,,{_ass_escape(e['text'])}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(lines) + "\n")
    return path


# ── 백엔드 실행 ────────────────────────────────────────────────────────────
def _words_from_faster_whisper(path: str, p: dict[str, Any]) -> dict[str, Any]:
    from faster_whisper import WhisperModel

    audio = load_audio_16k(path)
    model = WhisperModel(str(p["model"]), device=str(p["device"]) if p["device"] != "auto" else "cpu",
                         compute_type=str(p["compute_type"]))
    lang = None if str(p["language"]).lower() == "auto" else str(p["language"])
    kw: dict[str, Any] = dict(word_timestamps=True, vad_filter=bool(p["vad_filter"]),
                              beam_size=int(p["beam_size"]))
    if lang:
        kw["language"] = lang
    if p.get("initial_prompt"):
        kw["initial_prompt"] = str(p["initial_prompt"])
    segments_iter, info = model.transcribe(audio, **kw)
    words: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    for si, s in enumerate(segments_iter):
        seg_words = []
        for w in (s.words or []):
            seg_words.append({"word": w.word, "start": float(w.start), "end": float(w.end),
                              "score": round(float(getattr(w, "probability", 0.0)), 4)})
        for w in seg_words:
            words.append({**w, "segment": si})
        segments.append({"index": si, "start": round(float(s.start), 3), "end": round(float(s.end), 3),
                         "text": s.text.strip(), "words": seg_words})
    return {
        "language": getattr(info, "language", lang) or "ko",
        "language_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 4),
        "duration_s": round(float(getattr(info, "duration", len(audio) / 16000.0) or 0.0), 3),
        "words": words, "segments": segments,
    }


def _words_from_whisperx(path: str, p: dict[str, Any]) -> dict[str, Any]:
    import whisperx  # type: ignore

    device = str(p["device"]) if p["device"] != "auto" else ("cuda" if _nvidia_gpu() else "cpu")
    compute_type = str(p["compute_type"]) if device == "cpu" else "float16"
    model = whisperx.load_model(str(p["model"]), device, compute_type=compute_type,
                                language=None if str(p["language"]).lower() == "auto" else str(p["language"]))
    audio = whisperx.load_audio(path)
    result = model.transcribe(audio, batch_size=8)
    lang = result.get("language") or p["language"]
    aligned = result
    try:
        align_model, metadata = whisperx.load_align_model(language_code=lang, device=device)
        aligned = whisperx.align(result["segments"], align_model, metadata, audio, device,
                                 return_char_alignments=False)
    except Exception as e:  # 정렬 모델 다운로드 실패 등
        print(f"[whisperx_align_kit] 정렬 모델 실패 → 세그먼트 타임스탬프 유지: {e}", file=sys.stderr)
    words: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    for si, s in enumerate(aligned.get("segments", [])):
        seg_words = []
        for w in (s.get("words") or []):
            if w.get("start") is None or w.get("end") is None:
                continue
            seg_words.append({"word": str(w.get("word", "")), "start": float(w["start"]), "end": float(w["end"]),
                              "score": round(float(w.get("score", 0.0) or 0.0), 4)})
        for w in seg_words:
            words.append({**w, "segment": si})
        segments.append({"index": si, "start": round(float(s.get("start", 0.0)), 3),
                         "end": round(float(s.get("end", 0.0)), 3),
                         "text": str(s.get("text", "")).strip(), "words": seg_words})
    dur = float(aligned.get("duration") or (len(audio) / 16000.0 if hasattr(audio, "__len__") else 0.0))
    return {
        "language": lang, "language_probability": 0.0, "duration_s": round(dur, 3),
        "words": words, "segments": segments,
    }


# ── 메인 ──────────────────────────────────────────────────────────────────
def align_media(path: str, out_dir: str | None = None, name: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """미디어에서 단어 단위 타임스탬프 추출 → JSON/SRT/ASS 저장 + 리포트 dict 반환."""
    p = dict(DEFAULTS)
    for k, v in kwargs.items():
        if v is not None:
            p[k] = v
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    t0 = time.time()
    backend, wx_reason = detect_backend(str(p["backend"]))
    env = env_report()
    if backend == "whisperx":
        res = _words_from_whisperx(path, p)
    else:
        res = _words_from_faster_whisper(path, p)
    words = res["words"]
    cues = build_cues(words, max_chars=int(p["max_chars"]), max_duration=float(p["max_duration"]),
                      max_gap=float(p["max_gap"]), min_duration=float(p["min_duration"]))

    out_dir = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    name = name or os.path.splitext(os.path.basename(path))[0]
    formats = [str(f).lower() for f in (p["formats"] or [])]
    mode = str(p["srt_mode"]).lower()
    outputs: dict[str, str] = {}

    # 미디어 메타(있으면)
    media: dict[str, Any] = {"path": path, "bytes": os.path.getsize(path)}
    try:
        probe = probe_video(path)
        media.update({k: probe.get(k) for k in ("width", "height", "fps", "duration_s", "codec", "has_audio")})
    except Exception:
        media["duration_s"] = res.get("duration_s")

    rep: dict[str, Any] = {
        "tool": "whisperx_align_kit",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input": path,
        "media": media,
        "backend": backend,
        "whisperx_installed": bool(env.get("whisperx")),
        "whisperx_version": env.get("whisperx"),
        "backend_note": (None if backend == "whisperx" else
                         f"whisperx 미사용: {wx_reason or '자동 선택'} → faster-whisper 단어 타임스탬프(word_timestamps=True)로 대체. "
                         f"정확한 wav2vec2 강제 정렬은 Colab GPU 또는 whisperx_install.sh 참고."),
        "model": str(p["model"]),
        "compute_type": (str(p["compute_type"]) if backend == "faster-whisper" else
                         ("int8" if p["device"] == "cpu" else "float16")),
        "device": str(p["device"]),
        "language": res.get("language"),
        "language_probability": res.get("language_probability"),
        "duration_s": res.get("duration_s"),
        "word_count": len(words),
        "cue_count": len(cues),
        "words": words,
        "segments": res["segments"],
        "cues": cues,
        "options": {k: p[k] for k in ("max_chars", "max_duration", "max_gap", "min_duration", "beam_size", "vad_filter", "srt_mode")},
        "elapsed_s": round(time.time() - t0, 2),
        "outputs": outputs,
    }

    if "srt" in formats:
        if mode in ("cue", "both"):
            outputs["srt"] = write_srt([{"start": c["start"], "end": c["end"], "text": c["text"]} for c in cues],
                                       os.path.join(out_dir, f"{name}.srt"))
        if mode in ("word", "both"):
            w_entries = [{"start": w["start"], "end": w["end"], "text": str(w["word"]).strip()} for w in words]
            outputs["srt_words"] = write_srt(w_entries, os.path.join(out_dir, f"{name}.words.srt"))
    if "ass" in formats:
        entries = ([{"start": c["start"], "end": c["end"], "text": c["text"]} for c in cues] if mode != "word"
                   else [{"start": w["start"], "end": w["end"], "text": str(w["word"]).strip()} for w in words])
        outputs["ass"] = write_ass(entries, os.path.join(out_dir, f"{name}.ass"), font=str(p["ass_font"]),
                                   fontsize=int(p["ass_fontsize"]), playres=tuple(p["ass_playres"]),
                                   margin_v=int(p["ass_margin_v"]), outline=float(p["ass_outline"]))
    if "json" in formats:
        jp = os.path.join(out_dir, f"{name}.words.json")
        rep["outputs"]["json"] = jp
        os.makedirs(os.path.dirname(os.path.abspath(jp)) or ".", exist_ok=True)
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return rep


def _fmt(rep: dict[str, Any]) -> str:
    lines = [
        f"whisperx_align_kit — backend={rep['backend']} (whisperx_installed={rep['whisperx_installed']}) · "
        f"model={rep['model']} · lang={rep['language']} ({rep['language_probability']})",
        f"  input : {rep['input']}  ({rep['media'].get('duration_s')}s)",
        f"  words : {rep['word_count']}개 · cues: {rep['cue_count']}개 · elapsed {rep['elapsed_s']}s",
    ]
    if rep.get("backend_note"):
        lines.append("  note  : " + rep["backend_note"])
    for c in rep["cues"][:12]:
        lines.append(f"    {c['index']:>2d}  {srt_timestamp(c['start'])} → {srt_timestamp(c['end'])}  {c['text']}")
    if len(rep["cues"]) > 12:
        lines.append(f"    … 외 {len(rep['cues']) - 12}개 자막")
    for k, v in (rep.get("outputs") or {}).items():
        lines.append(f"  out[{k}] : {v}")
    return "\n".join(lines)


def _install(dry_run: bool = False) -> int:
    env = env_report()
    print("[whisperx_align_kit] 환경 점검:")
    print(json.dumps(env, ensure_ascii=False, indent=2))
    if not os.path.exists(_INSTALL_SH):
        print(f"설치 스크립트를 찾을 수 없습니다: {_INSTALL_SH}")
        return 2
    cmd = ["bash", _INSTALL_SH, "--install"] + (["--dry-run"] if dry_run else [])
    print("실행:", " ".join(cmd))
    return subprocess.run(cmd).returncode


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WhisperX 단어 단위 자막 정렬 래퍼 (faster-whisper 폴백 포함)")
    ap.add_argument("-i", "--in", dest="inp", default=None, help="입력 영상/오디오")
    ap.add_argument("--out-dir", default=None, help="출력 폴더(기본: 입력 폴더)")
    ap.add_argument("--name", default=None, help="출력 파일 접두사(기본: 입력 파일명)")
    ap.add_argument("--backend", default="auto", choices=["auto", "whisperx", "faster-whisper"])
    ap.add_argument("--model", default=None, help="모델명/경로 (기본 small)")
    ap.add_argument("--language", default=None, help="언어 코드 (기본 ko, auto=자동감지)")
    ap.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    ap.add_argument("--compute-type", default=None, help="faster-whisper compute_type (기본 int8)")
    ap.add_argument("--beam-size", type=int, default=None)
    ap.add_argument("--vad-filter", action="store_true", help="faster-whisper VAD 필터 사용")
    ap.add_argument("--initial-prompt", default=None, help="고유명사 힌트(예: '브랜드명, 제품명')")
    ap.add_argument("--formats", nargs="+", default=None, choices=["json", "srt", "ass"], help="출력 형식(기본 json srt ass)")
    ap.add_argument("--srt-mode", default=None, choices=["cue", "word", "both"], help="SRT/ASS 구문 단위(cue) 또는 단어 단위(word/both)")
    ap.add_argument("--max-chars", type=int, default=None, help="자막 한 줄 최대 글자(기본 18)")
    ap.add_argument("--max-duration", type=float, default=None, help="자막 한 개 최대 길이 초(기본 3.0)")
    ap.add_argument("--max-gap", type=float, default=None, help="단어 사이 최대 침묵 초(기본 0.6)")
    ap.add_argument("--min-duration", type=float, default=None, help="자막 최소 길이 초(기본 0.35)")
    ap.add_argument("--ass-font", default=None)
    ap.add_argument("--ass-fontsize", type=int, default=None)
    ap.add_argument("--ass-margin-v", type=int, default=None)
    ap.add_argument("--env", action="store_true", help="환경 점검만 출력")
    ap.add_argument("--install-check", action="store_true", help="whisperx 설치 안전성 점검만")
    ap.add_argument("--install", action="store_true", help="whisperx_install.sh --install 실행(격리 venv)")
    ap.add_argument("--dry-run", action="store_true", help="--install 과 함께: 명령만 출력")
    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.env or a.install_check:
        print(json.dumps(env_report(), ensure_ascii=False, indent=2))
        return 0
    if a.install:
        return _install(dry_run=a.dry_run)
    if not a.inp:
        ap.error("-i/--in 입력이 필요합니다 (또는 --install-check / --install)")
    kw: dict[str, Any] = {}
    for k in ("model", "language", "device", "compute_type", "beam_size", "initial_prompt", "srt_mode",
              "max_chars", "max_duration", "max_gap", "min_duration", "ass_font", "ass_fontsize", "ass_margin_v"):
        v = getattr(a, k, None)
        if v is not None:
            kw[k] = v
    if a.backend:
        kw["backend"] = a.backend
    if a.formats:
        kw["formats"] = a.formats
    if a.vad_filter:
        kw["vad_filter"] = True
    rep = align_media(a.inp, out_dir=a.out_dir, name=a.name, **kw)
    print(_fmt(rep))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
