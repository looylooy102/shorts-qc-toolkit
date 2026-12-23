# video_kit — 무료·오픈소스 쇼츠/릴스 자동 검수·품질 툴킷

**PySceneDetect · ffmpeg-quality-metrics/VMAF · straightness_qc · symbol_safety_qc · ocr_garble_qc · loop_continuity_qc · `-14 LUFS` 마스터링 가이드**를 한곳에 묶은 쇼츠·릴스 제작용 QC(품질 검수) & 품질 업 툴킷입니다.

업로드 직전에 "이 영상, 올려도 될까?"를 눈으로만 보지 말고 **숫자와 시트로 확인**하세요.
모든 모듈은 외부 API·유료 서비스 없이 **로컬에서 무료로** 동작하고, 없는 의존성은 자동으로 가벼운 폴백을 씁니다.

```
업로드 전 검수(qc_audit_kit)  →  장면·플래시(scene_cut_qc)  →  화질(vmaf_quality_qc)
        ↓                              ↓                              ↓
  UI 가이드 시트                  컷/페이드 타임코드            PSNR·SSIM·VMAF + HTML
  -14 LUFS / True Peak
  프레임 급변 · ASR 대본 비교
```

## 무엇을 검수하나요?

| 모듈 | 하는 일 | 입력 | 출력 |
|---|---|---|---|
| **`qc_audit_kit`** | 업로드 전 ALL-IN-ONE 검수: 2fps **UI 안전영역 가이드 콘택트시트**, ffprobe 스펙, **ebur128 음량(-14 LUFS ±0.5 / TP ≤ -1.0)**, 프레임 급변(점프·플리커·흑프레임), 선택 ASR 대본 비교 | MP4 | 콘솔 요약 + JSON + 가이드 PNG |
| **`scene_cut_qc`** | PySceneDetect(Content/Adaptive/Threshold) **장면 전환 · 화면 튐(flash/jump) · 페이드** 검수. 미설치 시 OpenCV 폴백 | MP4 | JSON + 콘솔 |
| **`vmaf_quality_qc`** | **PSNR · SSIM · VMAF** 프레임별 화질 점수 + **오프라인 HTML 리포트**(인라인 SVG 차트) / JSON. `libvmaf` 미지원이면 PSNR·SSIM 폴백 | ref + dist MP4 | JSON + HTML |
| **`straightness_qc`** | 긴 직선 구조물의 **S자 꺾임 · 휘어짐** — LSD 선분 체인 + 로버스트 직선 피트 잔차/꺾임각 → PASS/WARN/FAIL | 영상/이미지 | JSON + 가이드/잔차 시트 PNG |
| **`symbol_safety_qc`** | **붉은 계열 방사형 선버스트 · 욱일기/일장기 유사** 패턴 탐지(적색 비중 + hub 방사 정렬 + 각도 FFT + 적색 원판) | 영상/이미지 | JSON + 시트 PNG |
| **`ocr_garble_qc`** | 소품·배경·표시창의 **깨진 글자/숫자/로고/워터마크 의심 영역** (OCR 백엔드 있으면 판독, 없으면 휴리스틱) | 영상/이미지 | JSON + 시트 PNG |
| **`loop_continuity_qc`** | **루프 쇼츠 연속성** — 첫↔끝 프레임 SSIM/히스토그램/L1 + 인접 프레임 급변(cut/flash/pop_in) | MP4 | JSON + MAD 시트 PNG |
| **`banner_safezone_kit`** | 9:16 **UI 안전영역**(상단 24%·우측 16%·하단 28%)을 피해 1줄 배너 합성 + 가이드 프리뷰 | 영상/이미지 | 합성 MP4/PNG + JSON |
| **`verify_render`** | ffprobe 메타 점검 + 대표 프레임 **평균 밝기(Luma)** 프로브 | MP4 | dict/JSON |
| `video_upscale_fps_kit` | 1080p **Lanczos 업스케일** + **48/60fps 프레임 보간** + 0.5초 **눈검수 시트** | MP4 | MP4 + 시트 PNG |
| `camera_fx_kit` | FFmpeg **카메라 워킹**: slow zoom · crash zoom · speed ramp · impact shake + 분할 컷 concat | MP4 | MP4 |
| `whisperx_align_kit` | **단어 단위 자막 타임스탬프** → JSON/SRT/ASS (WhisperX, 미설치 시 faster-whisper 폴백) | 영상/오디오 | words.json · srt · ass |
| `colab_video2x_esrgan_rife.ipynb` | 무료 Colab GPU: **Real-ESRGAN ×1.5** 업스케일 + **Practical-RIFE ×2.5**(24→60fps) 노트북 | Colab | MP4 |

> 판정 등급은 공통적으로 **PASS / WARN / FAIL** 이며, 각 리포트 JSON에 `verdict` 와 `reasons` 가 들어갑니다.

---

## 설치

### 1) 필수

- **Python 3.10+**
- **FFmpeg / ffprobe** (PATH에 있어야 함). VMAF까지 쓰려면 `libvmaf` 가 포함된 빌드

```bash
# Ubuntu/Debian 예시
sudo apt-get update && sudo apt-get install -y ffmpeg
```

### 2) 파이썬 패키지

```bash
git clone https://github.com/looylooy102/shorts-qc-toolkit.git video_kit_repo
cd video_kit_repo
pip install -r requirements.txt
```

- 필수: `numpy`, `opencv-python-headless`, `Pillow`
- 선택(없어도 자동 폴백으로 동작):
  - `scenedetect` — `scene_cut_qc` (PySceneDetect)
  - `ffmpeg-quality-metrics` — `vmaf_quality_qc`
  - `faster-whisper` — `whisperx_align_kit` 폴백

> `scenedetect` 를 설치하면 GUI 빌드 `opencv-python` 이 함께 깔려 `opencv-python-headless` 와 충돌할 수 있습니다.
> 그럴 때는 `pip install --no-deps scenedetect platformdirs` 로 설치하세요(이미 `cv2` 가 있으므로 동작합니다).

### 3) 폰트(선택)

시트 PNG 의 한글 라벨은 시스템의 **Noto Sans CJK / NanumGothic** 을 자동 탐색합니다.
경로가 다르면 환경변수로 지정하세요.

```bash
export VIDEO_KIT_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc
```

---

## 빠른 실행 (CLI)

모든 모듈은 `python3 -m video_kit.<모듈>` 형태로 실행합니다. 모든 CLI 에 `--help` 가 있습니다.

### 1) 업로드 전 한 번에 — `qc_audit_kit`

```bash
python3 -m video_kit.qc_audit_kit -i upload1080.mp4
python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --script-file script.txt --asr-model small
python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --no-sheet --no-asr --json
```

```
🎯 QC 검수 — PASS ✅ · upload1080.mp4
   스펙: 1080×1920 · 30fps · 12.00s · 360f · 14.20MB
   음량: I=-14.1 LUFS (OK) · TP=-1.6 dBFS (OK) · LRA=5.0
   프레임: 360프레임 · 점프 0 · 플리커 0 · 단발이상 0 · 흑프레임 0구간(0s)
   🖼 UI 가이드 시트: video_kit/out/qc_sheet_upload1080.png (24컷 · 1170×1254)
```

- 기준: `I = -14.0 ± 0.5 LUFS`, `TP ≤ -1.0 dBFS`
- 시트에는 상단 24% / 하단 28% / 우측 16% 차단구역과 **자막 황금 밴드**가 빨강·노랑으로 그려집니다.

### 2) 장면 전환 · 플래시 · 페이드 — `scene_cut_qc`

```bash
python3 -m video_kit.scene_cut_qc -i video.mp4 --json scene.json
python3 -m video_kit.scene_cut_qc -i video.mp4 --detector adaptive --threshold 3.0 --json scene.json
python3 -m video_kit.scene_cut_qc -i video.mp4 --detector all --json scene_all.json
python3 -m video_kit.scene_cut_qc -i video.mp4 --fallback      # OpenCV 폴백 강제
```

### 3) 화질 비교 — `vmaf_quality_qc`

```bash
python3 -m video_kit.vmaf_quality_qc --check
python3 -m video_kit.vmaf_quality_qc --ref original.mp4 --dist upload1080.mp4 --json q.json --html q.html
python3 -m video_kit.vmaf_quality_qc --ref original.mp4 --sample-crf 32 --json q.json --html q.html
```

- 기본 판정: VMAF PASS ≥ 93 · WARN ≥ 80 / SSIM PASS ≥ 0.98 / PSNR PASS ≥ 40dB (CLI 로 조정)
- `--html` 은 외부 CSS/JS/폰트/이미지가 없는 **자기완결형 오프라인 리포트**입니다.

### 4) 직선 휘어짐 · 금지 상징 · 깨진 글자 · 루프 — 한 파일씩

```bash
# 긴 직선이 S자로 휘었는가
python3 -m video_kit.straightness_qc -i video.mp4 --out-sheet qc.png --json qc.json

# 붉은 방사형 선버스트 / 욱일기·일장기 유사 패턴
python3 -m video_kit.symbol_safety_qc -i cover.jpg --json qc.json --sheet qc.png

# 깨진 글자/로고/워터마크 의심 영역 (상단 배너 캡션은 제외 가능)
python3 -m video_kit.ocr_garble_qc -i cover.jpg --allow-banner-region --json qc.json --sheet qc.png

# 루프 쇼츠 첫↔끝 연속성 + 급변
python3 -m video_kit.loop_continuity_qc -i banner_1080.mp4 --json loop.json --sheet loop_qc.png
```

### 5) 9:16 안전영역 배너 — `banner_safezone_kit`

```bash
python3 -m video_kit.banner_safezone_kit --in cover.jpg --text "It wouldn't stay parked." --preview preview.png --json preview.json
python3 -m video_kit.banner_safezone_kit --in in.mp4 --text "..." --out out.mp4 --y-min 480
```

### 6) 품질 업: 업스케일/보간 · 카메라 워킹 · 자막 정렬

```bash
# 1080p 업스케일 + 60fps 보간 + 0.5초 눈검수 시트
python3 -m video_kit.video_upscale_fps_kit -i in.mp4 --mode action -o out.mp4

# 카메라 워킹 (slow zoom / crash zoom / speed ramp / impact shake) + 분할 컷 concat
python3 -m video_kit.camera_fx_kit slow-zoom -i in.mp4 -o out.mp4 --zoom 1.15
python3 -m video_kit.camera_fx_kit crash-zoom -i in.mp4 -o out.mp4 --at 1.2
python3 -m video_kit.camera_fx_kit speed-ramp -i in.mp4 -o out.mp4 --at 2.0 --slow 0.3
python3 -m video_kit.camera_fx_kit impact-shake -i in.mp4 -o out.mp4 --at 2.0 --frames 4
python3 -m video_kit.camera_fx_kit concat -i a.mp4 b.mp4 -o joined.mp4 --mode uniform

# 단어 단위 자막 타임스탬프 → words.json / srt / ass
python3 -m video_kit.whisperx_align_kit -i video.mp4 --language ko --out-dir out
python3 -m video_kit.whisperx_align_kit -i video.mp4 --language ko --out-dir out --srt-mode both --formats json srt ass
```

- `whisperx` 가 없으면 `faster-whisper` 로 자동 폴백합니다. 설치 안내는 [`video_kit/whisperx_colab_guide.md`](video_kit/whisperx_colab_guide.md), 로컬 격리 설치는 `video_kit/whisperx_install.sh` 를 참고하세요.
- 무료 Colab GPU 업스케일·보간 노트북: [`video_kit/colab_video2x_esrgan_rife.ipynb`](video_kit/colab_video2x_esrgan_rife.ipynb)

---

## Python API 예시

```python
from video_kit import qc_audit_kit as qa, scene_cut_qc as sq

report = qa.audit("upload1080.mp4", script="이 영상의 대본…")
print(report["pass"], report["audio"]["integrated_lufs"], report["sheet"]["path"])

rep = sq.analyze("upload1080.mp4", detector="content", json_out="scene.json")
print(rep["verdict"], rep["counts"], rep["cuts"])
```

```python
from video_kit import straightness_qc as stq, loop_continuity_qc as lq

st = stq.analyze("video.mp4", out_sheet="straightness.png", json_out="straightness.json")
print(st["verdict"], st["frames"][0]["structures"][0]["pp_pct"])

lp = lq.analyze("loop.mp4", json_out="loop.json")
print(lp["verdict"], lp["first_last"]["ssim"], lp["events"])
```

---

## `-14 LUFS` 마스터링 가이드

쇼츠·릴스·틱톡은 재생 시 음량을 자동 정규화하므로, 최종본을 **Integrated -14 LUFS · True Peak ≤ -1.0 dBTP** 로
맞춰 두면 플랫폼이 볼륨을 건드리지 않습니다. `qc_audit_kit` 이 이 기준으로 자동 판정합니다.

- 측정: `ffmpeg -i out.mp4 -af ebur128=peak=true -f null -`
- 맞추기: **two-pass `loudnorm`** (`I=-14:TP=-1.0:LRA=11:linear=true`)
- 자세한 명령어·헬퍼 스크립트·흔한 문제 처방: **[`docs/lufs_mastering_guide.md`](docs/lufs_mastering_guide.md)**

---

## 추천 워크플로

1. **제작 후**: `video_upscale_fps_kit` → `camera_fx_kit`(필요 시)
2. **자막**: `whisperx_align_kit` → `banner_safezone_kit`(상단 1줄 배너)
3. **마스터링**: `docs/lufs_mastering_guide.md` 의 two-pass `loudnorm` → `-14 LUFS`
4. **업로드 전 검수**:
   ```bash
   python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --no-asr
   python3 -m video_kit.scene_cut_qc -i upload1080.mp4 --json scene.json
   python3 -m video_kit.loop_continuity_qc -i upload1080.mp4 --json loop.json   # 루프 쇼츠라면
   ```
5. **재인코딩·업스케일을 했다면**: `vmaf_quality_qc --ref original.mp4 --dist upload1080.mp4 --html q.html`

---

## 저장소 구조

```
video_kit_repo/
├─ README.md
├─ LICENSE                     (MIT)
├─ requirements.txt
├─ RELEASE_NOTES_v1.0.md
├─ docs/
│  └─ lufs_mastering_guide.md  (-14 LUFS two-pass loudnorm 가이드)
└─ video_kit/
   ├─ __init__.py
   ├─ qc_audit_kit.py          업로드 전 ALL-IN-ONE 검수
   ├─ scene_cut_qc.py          장면 전환 · 플래시 · 페이드
   ├─ vmaf_quality_qc.py       PSNR · SSIM · VMAF + HTML 리포트
   ├─ straightness_qc.py       직선 꺾임 · 휘어짐
   ├─ symbol_safety_qc.py      붉은 방사형 선버스트 · 유사 상징
   ├─ ocr_garble_qc.py         깨진 글자 · 로고 · 워터마크 의심 영역
   ├─ loop_continuity_qc.py    루프 연속성 · 급변
   ├─ banner_safezone_kit.py   9:16 UI 안전영역 배너 합성
   ├─ verify_render.py         ffprobe 메타 · Luma 프로브
   ├─ video_upscale_fps_kit.py 1080p 업스케일 · 48/60fps 보간 · 눈검수 시트
   ├─ camera_fx_kit.py         FFmpeg 카메라 워킹 · 분할 컷 concat
   ├─ whisperx_align_kit.py    단어 단위 자막 정렬 (faster-whisper 폴백)
   ├─ whisperx_install.sh      WhisperX 격리 venv 설치 스크립트
   ├─ whisperx_colab_guide.md  WhisperX 무료 Colab GPU 가이드
   └─ colab_video2x_esrgan_rife.ipynb  Colab 업스케일·보간 노트북
```

---

## 라이선스

[MIT](LICENSE) — 자유롭게 사용·수정·재배포할 수 있습니다.
`vmaf_quality_qc` 는 ffmpeg-quality-metrics(MIT)와 FFmpeg `libvmaf` 를, `scene_cut_qc` 는 PySceneDetect(BSD-3-Clause)를 사용하며,
Colab 노트북은 Real-ESRGAN(BSD-3-Clause) · Practical-RIFE(MIT) · GFPGAN(Apache-2.0) · Video2X(AGPL-3.0, 프로그램 라이선스)를 참고합니다.

---

## 실전 가이드 & 리소스

이 툴킷을 실제 수익 파이프라인·자동화에 어떻게 붙이는지 정리한 글들입니다.

- 📘 **크몽 전자책 실전 가이드 PDF** — 무자본 부업 4개 파이프라인 실전 가이드: https://kmong.com/gig/929015
- ✍️ **블로그** (자동화·생활 팁): https://looylooy102.github.io/blog/
- 🐦 **X** (업데이트 소식): https://x.com/looylooy100

---

## English summary

**video_kit** is a free, open-source QC & quality toolkit for YouTube Shorts / Reels / TikTok creators.
It bundles pre-flight checks with zero paid APIs:

- **`qc_audit_kit`** — 2 fps UI safe-zone contact sheet, ffprobe + ebur128 loudness check (`-14 LUFS`, TP ≤ -1.0 dBFS), frame-jump/flicker/black-frame detection, optional ASR script comparison.
- **`scene_cut_qc`** — scene cuts, flashes/jumps, and fades via PySceneDetect (OpenCV fallback).
- **`vmaf_quality_qc`** — PSNR / SSIM / VMAF per-frame scores with an offline, self-contained HTML report.
- **`straightness_qc`**, **`symbol_safety_qc`**, **`ocr_garble_qc`**, **`loop_continuity_qc`** — bent-straight-structure detection, red sunburst / banned-symbol similarity, garbled-text detection, and seamless-loop continuity.
- **`banner_safezone_kit`** — 9:16 UI-safe one-line banner compositing; **`video_upscale_fps_kit`** — 1080p Lanczos upscale + 48/60 fps interpolation + audit sheet; **`camera_fx_kit`** — FFmpeg camera moves; **`whisperx_align_kit`** — word-level subtitle alignment (WhisperX with faster-whisper fallback); plus a free Colab notebook (Real-ESRGAN + Practical-RIFE).
- **`docs/lufs_mastering_guide.md`** — a practical two-pass `loudnorm` guide to hit `-14 LUFS` / `-1.0 dBTP`.

```bash
pip install -r requirements.txt     # requires Python 3.10+, FFmpeg (ffprobe)
python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --no-asr
```

MIT licensed. Issues and PRs are welcome.
