# -14 LUFS 마스터링 가이드 (쇼츠·릴스·틱톡)

쇼츠·릴스·틱톡은 재생할 때 플랫폼이 음량을 자동으로 맞춘다(정규화). 그래서 **처음부터 -14 LUFS 근처로 맞춰 두면**
플랫폼이 볼륨을 깎거나 올리지 않아 의도한 다이내믹이 그대로 유지된다.
`qc_audit_kit` 은 아래 기준으로 자동 판정한다.

| 항목 | 기준값 | 허용 |
|---|---|---|
| Integrated Loudness (I) | **-14.0 LUFS** | ±0.5 LU (`-14.5 ~ -13.5`) |
| True Peak (TP) | **≤ -1.0 dBTP** (`-1.0 dBFS` 상한) | 초과 시 FAIL |
| LRA (Loudness Range) | 참고값(리포트만) | — |

> 기준값은 `video_kit/qc_audit_kit.py` 의 `TARGET_LUFS = -14.0`, `TARGET_TP_DBFS = -1.0`,
> `LUFS_TOLERANCE = 0.5` 와 같다.

---

## 1) 먼저 재보기 — ebur128

```bash
ffmpeg -hide_banner -nostats -i upload1080.mp4 -af ebur128=peak=true -f null - 2>&1 | tail -20
```

출력의 `Summary:` 아래에서 확인한다.

```
Integrated loudness:
    I:         -13.8 LUFS
    Threshold: -24.1 LUFS

Loudness range:
    LRA:         4.2 LU

True peak:
    Peak:       -1.4 dBFS
```

또는 툴킷으로 한 번에:

```bash
python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --no-asr
# →  음량: I=-13.8 LUFS (OK) · TP=-1.4 dBFS (OK) · LRA=4.2
```

---

## 2) 두 번에 나눠 정확히 맞추기 — two-pass loudnorm

`loudnorm` 은 1패스로 돌리면 동적인(dynamic) 모드로 동작해 피크·음량이 흔들릴 수 있다.
**1패스로 측정값을 뽑고 → 2패스에서 linear 모드로 적용**하는 것이 정석이다.

### 1패스 — 측정

```bash
ffmpeg -hide_banner -nostats -i input.mp4 \
  -af loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json -f null - 2>&1 | tail -20
```

`{ ... }` 로 나오는 JSON 에서 `input_i`, `input_tp`, `input_lra`, `input_thresh`, `target_offset` 을 복사한다.

### 2패스 — 적용 (영상은 재인코딩 없이 복사)

```bash
ffmpeg -i input.mp4 -c:v copy \
  -af "loudnorm=I=-14:TP=-1.0:LRA=11:linear=true:print_format=summary\
:measured_I=-18.32:measured_TP=-3.11:measured_LRA=6.20:measured_thresh=-28.60:offset=0.31" \
  -c:a aac -b:a 192k -ar 48000 -movflags +faststart out14.mp4
```

- `-c:v copy` 로 영상 스트림은 그대로 두고 오디오만 다시 만든다.
- 다시 잴 때 `I` 가 ±0.5 LU 안이 아니면 `measured_*` 값을 최신 측정값으로 바꿔 한 번 더 돌린다.
- True Peak 가 -1.0 을 넘으면 `TP=-1.5` 처럼 상한을 조금 낮춰 잡는다(AAC 인코딩 후 피크가 살짝 올라갈 수 있음).

### 한 번에 돌리는 헬퍼 (bash + python)

```bash
#!/usr/bin/env bash
# loudnorm_two_pass.sh input.mp4 output.mp4
set -euo pipefail
in="$1"; out="${2:-${1%.*}_lufs14.mp4}"
json=$(ffmpeg -hide_banner -nostats -i "$in" -af loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
vals=$(python3 - "$json" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(f"measured_I={d['input_i']}:measured_TP={d['input_tp']}:measured_LRA={d['input_lra']}"
      f":measured_thresh={d['input_thresh']}:offset={d['target_offset']}")
PY
)
ffmpeg -y -i "$in" -c:v copy \
  -af "loudnorm=I=-14:TP=-1.0:LRA=11:linear=true:print_format=summary:${vals}" \
  -c:a aac -b:a 192k -ar 48000 -movflags +faststart "$out"
echo "→ $out"
```

---

## 3) 흔한 문제와 처방

| 증상 | 원인 | 처방 |
|---|---|---|
| `I` 가 -10 ~ -12 LUFS 처럼 높다 | BGM·효과음·목소리를 각각 크게 올림 | two-pass loudnorm 으로 -14 로 내린다. 피크가 걸려 못 내리면 먼저 **리미터**로 피크를 잡는다 |
| `TP` 가 0 dBFS / 양수 | 클리핑 | 마스터 버스에 리미터(ceiling -1.0 ~ -1.5 dBTP)를 걸고 다시 측정 |
| `I` 가 -20 LUFS 이하로 낮다 | 전체 볼륨 부족 | loudnorm 이득 보정(two-pass) |
| 오디오가 없다(`has_audio=False`) | 무음 영상 | `-i` 파일에 오디오 스트림이 있는지 `ffprobe` 로 확인 |
| 인코딩 후 `I` 가 0.3~0.5 LU 밀림 | AAC 손실 압축 | AAC 로 만든 **최종 파일**을 다시 재서 ±0.5 안인지 확인 |

---

## 4) 업로드 전 최종 체크리스트

1. `python3 -m video_kit.qc_audit_kit -i upload1080.mp4 --no-asr` → `PASS ✅`
   - 음량: `I = -14 ± 0.5`, `TP ≤ -1.0`
   - 프레임: 점프/플리커/흑프레임 0
   - UI 가이드 콘택트시트에서 자막·배너가 안전영역 안에 있는지 눈으로 확인
2. `python3 -m video_kit.scene_cut_qc -i upload1080.mp4` → 원하지 않는 컷·플래시·페이드가 없는지
3. 루프 쇼츠라면 `python3 -m video_kit.loop_continuity_qc -i upload1080.mp4 --json loop.json`
4. 재인코딩·업스케일을 했다면 `python3 -m video_kit.vmaf_quality_qc --ref original.mp4 --dist upload1080.mp4 --json q.json --html q.html`

> 참고: 유튜브·틱톡은 재생 시 약 -14 LUFS 를 기준으로 정규화하는 것으로 알려져 있다.
> 플랫폼이 바뀌거나 목표를 바꾸고 싶으면 `qc_audit_kit.py` 의 `TARGET_LUFS` / `TARGET_TP_DBFS` 만 수정하면 된다.
