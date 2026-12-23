# WhisperX 무료 Colab GPU 가이드

`video_kit/whisperx_align_kit.py` 의 **whisperx 백엔드**를 무료 Google Colab GPU(T4)에서 쓰는 방법.
whisperx 는 wav2vec2 **강제 정렬(forced alignment)** 로 단어 경계를 더 정확하게 잡고 단어별 `score` 를 준다.

> GPU·RAM 이 부족한 로컬 환경에서는 `whisperx`/`torch` 설치가 과도할 수 있다.
> 그럴 때는 이 모듈이 자동으로 `faster-whisper` 로 폴백한다(단어 단위 JSON/SRT/ASS 동일 출력).
> 로컬 설치가 필요하면 `whisperx_install.sh` 를 참고한다.

## 1) Colab 노트북에서 (권장)

```python
# 1) GPU 확인 (런타임 → 런타임 유형 변경 → T4 GPU)
!nvidia-smi -L

# 2) WhisperX 설치 (Colab 에는 CUDA torch 가 이미 있으므로 whisperx 만 추가)
!pip install -q whisperx

# 3) video_kit 가져오기 — 이 저장소를 클론하거나, 압축한 폴더를 Drive 에 올려 압축 해제
!git clone -q https://github.com/<your-account>/<repo>.git /content/repo
#   또는: from google.colab import drive; drive.mount('/content/drive')
#         !unzip -q -o "/content/drive/MyDrive/video_kit.zip" -d /content/

# 4) 단어 단위 정렬 실행
%cd /content/repo
!python -m video_kit.whisperx_align_kit \
  -i "/content/drive/MyDrive/videos/example.mp4" \
  --backend whisperx --model small --language ko \
  --out-dir /content/drive/MyDrive/videos/align_out \
  --formats json srt ass --srt-mode both
```

## 2) 산출물

| 파일 | 내용 |
|---|---|
| `<name>.words.json` | `words[]` (word, start, end, score, segment) · `segments[]` · `cues[]` · 메타(backend·model·language) |
| `<name>.srt` | 구문(cue) 단위 SRT — 단어 타임스탬프로 만든 정확한 시작/끝 |
| `<name>.words.srt` | `--srt-mode word|both` 시 단어 1개 = 자막 1줄 |
| `<name>.ass` | 9:16 숏폼 스타일 ASS (`PlayResX 1080`, `PlayResY 1920`, 흰 글씨·검정 외곽선, 하단 여백 220px) |

## 3) 자주 쓰는 옵션

- `--model small|medium|large-v3` — 무료 T4 16GB 는 `medium`/`large-v3` 도 가능(int8/float16). 속도는 `small` 권장.
- `--srt-mode cue|word|both` — 기본 cue(최대 18자·3초·침묵 0.6초 기준으로 구문 묶음)
- `--max-chars 18 --max-duration 3.0 --max-gap 0.6` — 자막 줄바꿈/분할 기준
- `--initial-prompt "브랜드명, 제품명, 고유명사"` — 고유명사 인식 힌트
- `--ass-font "Noto Sans KR" --ass-fontsize 72 --ass-margin-v 260` — ASS 스타일 조정
- `--srt-mode word` 는 단어별 자막(노래 가사·강조 자막), 기본 cue 는 일반 대화 자막용

## 4) 로컬 GPU PC 에서 격리 설치는 `whisperx_install.sh`

```bash
bash video_kit/whisperx_install.sh --check                  # RAM/GPU/디스크 점검
bash video_kit/whisperx_install.sh --install --dry-run      # 실행할 명령 미리보기
bash video_kit/whisperx_install.sh --install                # 격리 venv(.venv_whisperx) + CPU 전용 torch + whisperx
```

설치 후:

```bash
PYTHONPATH=. video_kit/.venv_whisperx/bin/python -m video_kit.whisperx_align_kit \
  --backend whisperx -i video.mp4 --language ko --out-dir out --formats json srt ass --srt-mode both
```

## 5) 참고 사항

- `faster-whisper` 내장 `decode_audio` 가 일부 `av` 버전과 호환되지 않는 경우가 있어, 이 래퍼는 **ffmpeg 로 16kHz 모노 PCM 직접 디코드** 후 전달한다.
- whisperx 정렬 모델 로드가 실패하면 세그먼트 타임스탬프로 계속 진행하도록 방어돼 있다.
