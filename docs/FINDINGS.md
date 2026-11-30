# FINDINGS — 코드로 확인한 사실 (CLAUDE.md §2.2)

- 업스트림: `third_party/Auffusion` @ `f44233d1d0f6444653606b6189e090e999d79656` (2024-03-25)
- 체크포인트: HF `auffusion/auffusion` @ `211aeb853fe565a306bb164d1227505e70558529`
- 확인 환경: 맥북 (코드 읽기 + diffusers 0.18.2로 스케줄러 재현). 데스크탑 실측값은 `results/smoke/*.json`에서 채운다.

| # | 항목 | 결과 | 근거 |
|---|---|---|---|
| F1 | prediction_type | **`epsilon`** ✅ 가정과 같음 | `scheduler/scheduler_config.json` (HF), 로드: `auffusion_pipeline.py:508` |
| F2 | 스케줄러, timesteps | `PNDMScheduler`, `skip_prk_steps=true`, `steps_offset=1`, `timestep_spacing="leading"`. 100 steps → **모델 호출 101회**, `[991, 981, 981, 971, …, 11, 1]`, **t = 981 중복** | diffusers 0.18.2로 재현. 루프: `auffusion_pipeline.py:967` |
| F3 | CFG 위치·순서 | 임베딩 `cat([negative, prompt])` → `chunk(2)` = **(uncond, text)** ✅. **무조건부 임베딩은 빈 문자열 인코딩이 아니라 0 텐서** | `:767`, `:983–984`, `:736` |
| F4 | `latents=` 인자 | 받음. `latents.to(device)` 후 `× init_noise_sigma (=1.0)`. **dtype은 바꾸지 않음** (fp16 파이프라인에 fp32 latent를 주면 upstream은 autocast 없이는 에러) | `:895`, `:874–880` |
| F5 | latent 모양·dtype | `(B, 4, 32, 128)` (256×1024 / VAE 배율 8). dtype은 파이프라인 dtype. **`from_pretrained` 기본값이 `dtype=float16, device="cuda"`** | `:867`, `:490`, `:499–500` |
| F6 | 디코딩 경로 | `vae.decode(z / 0.18215)` → `(x/2 + 0.5).clamp(0,1)` (diffusers `VaeImageProcessor.denormalize`) → `denormalize_spectrogram`: 세로 뒤집기, **채널 0만 사용**, `× (ln200 − ln1e-5) + ln1e-5` → 자연로그 진폭 mel → HiFi-GAN | `:1000`, `:1011`, `:348–370`, `:1021–1022` |
| F7 | mel 정규화 | **데이터셋 평균·표준편차가 아님.** 고정 범위 min-max: log-mel을 `[ln 1e-5, ln 200] = [−11.51, 5.30]`로 clamp → `[0,1]` → VAE 입력 `[−1,1]`. 스칼라·고정값. ❌ **CLAUDE.md §1.2 가정과 다름** | `auffusion_pipeline.py:326–345`, `converter.py:109–` |
| F8 | wav → mel 함수 | `converter.py:177 get_mel_spectrogram_from_audio` (내부 `mel_spectrogram:61`, `dynamic_range_compression_torch:39` = `log(clamp(x, 1e-5))`) | `converter.py` |
| F9 | `alphas_cumprod` | `float32`, CPU. ᾱ(991) = 0.00513, ᾱ(1) = 0.99830 | diffusers 0.18.2 재현 |

## F7이 연구에 주는 의미 (보고 · 판단은 사용자)
1. **익스팬더 가설의 기준점이 바뀐다.** gain의 중심은 데이터셋 평균이 아니라 고정된 중간값이다. VAE 이미지 공간 0 = 정규화 0.5 = log-mel −3.11 (진폭 ≈ 0.045). 단, APG의 투영 기준은 VAE **latent** 원점이므로 이 점과 같다는 보장은 없다.
2. **오디오에서도 "잘림"이 문자 그대로 일어난다.** 디코딩한 mel이 `[0,1]` 밖으로 나가면 `clamp`로 잘린다. 바닥(0)에서 잘리면 `1e-5` 진폭(사실상 무음), 천장(1)에서 잘리면 진폭 200에 고정된다. 이미지의 픽셀 포화와 같은 구조이므로 `clip_low_ratio`, `clip_high_ratio`(clamp 전에 범위를 벗어난 비율)를 기준선 없이 바로 잴 수 있는 과포화 지표로 추가했다(`src/signal_metrics.py`).
3. 발표 슬라이드의 "데이터셋 평균 μ와 표준편차 s로 정규화" 문구는 고쳐야 한다.

## 구현상 결정 (DECISIONS 후보)
- 래퍼에서 latent는 float32로 유지하고 U-Net 입력만 파이프라인 dtype으로 바꾼다. fp32에서는 upstream과 같고(T7로 확인), fp16에서는 upstream보다 스케줄러 계산이 정밀하다.
- `w = 1`(`nocfg`)은 upstream처럼 무조건부 분기를 생략한다.
- PNDM 중복 timestep: 모델 호출마다 가이던스(모멘텀 포함)를 적용한다(CLAUDE.md §7.5 기본 정책). 빠른 실행에서는 모멘텀을 쓰지 않는다.
