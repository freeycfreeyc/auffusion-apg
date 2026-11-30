# CLAUDE.md — Auffusion × APG 과포화 분석 프로젝트 매뉴얼

이 문서는 Claude Code가 이 저장소에서 작업할 때 따르는 실행 매뉴얼이다.
모든 단계는 이 문서의 순서와 정의를 따른다. 문서와 코드가 충돌하면 **멈추고 사용자에게 보고**한다.

- 사용자 보고·질문은 **한국어**로 한다. 코드, 주석, 파일명은 영어로 쓴다.
- 레퍼런스 논문: Sadat, Hilliges, Weber, *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models*, ICLR 2025 (arXiv 2410.02416). 이하 "APG 논문".
- 대상 모델: Auffusion (https://github.com/happylittlecat2333/Auffusion, HF `auffusion/auffusion`).

---

## 0. 최우선 규칙 (항상 지킨다)

1. **숫자를 지어내지 않는다.** 보고서와 그림의 모든 수치는 `results/` 아래 CSV에서 계산된 것이어야 한다. CSV가 없으면 "미실행"이라고 쓴다.
2. **업스트림 코드를 수정하지 않는다.** `third_party/Auffusion/`는 읽기 전용이다. 필요한 변경은 `src/`에서 서브클래스, 복사본, 또는 래퍼로 한다.
3. **결과를 덮어쓰지 않는다.** 모든 실행은 새 `run_id` 폴더에 저장한다(§5.2).
4. **평가용 프롬프트로 하이퍼파라미터를 고르지 않는다.** r, β 선택은 개발용 프롬프트(`prompts/dev.json`)에서만 한다.
5. **같은 (프롬프트, seed)는 모든 조건에서 같은 초기 latent를 쓴다.** 초기 latent는 미리 만들어 저장하고 재사용한다(§5.1).
6. **확인이 필요한 사실은 코드를 읽어 확인하고 기록한다.** §2.2의 항목은 추측으로 진행하지 않는다.
7. **큰 GPU 작업 전에는 예상 시간을 보고하고 승인을 받는다.** 기준: 예상 3 GPU-시간 초과.
8. **Phase 순서를 건너뛰지 않는다.** 각 Phase의 "완료 기준"을 충족하고 사용자에게 보고한 뒤 다음으로 간다.
9. **실패를 숨기지 않는다.** 에러, NaN, 이상값, 가정 위반은 즉시 보고서의 "이슈" 절에 기록한다.
10. **모든 실행은 재현 가능해야 한다.** config, git 해시, 패키지 버전, GPU 정보, seed를 `meta.json`에 남긴다.

---

## 1. 프로젝트 요약

### 1.1 연구 질문
- **RQ1 (문제 확인):** Auffusion에서도 CFG의 w를 키우면 과포화가 생기는가? 오디오에서 과포화는 어떤 모습인가?
- **RQ2 (핵심):** APG는 정렬(CLAP) vs 분포 품질 trade-off를 완화하는가?
- **RQ3 (오디오 특화, 2차 이후):** 투영 기준점, 시간 구간별 투영 같은 변형이 더 나은가?
- **RQ4 (지난 연구 연결, 2차 이후):** APG는 PLADIS와 CFG의 충돌을 완화하는가?

### 1.2 핵심 가설: CFG는 "익스팬더"처럼 작동한다
Auffusion의 mel은 log 스케일이고 데이터셋 전체 평균 μ와 표준편차 s로 정규화된다: `m̃ = (m − μ) / s`.
CFG 업데이트의 평행 성분은 결과 전체에 gain k > 1을 곱한다. 정규화 공간에서 `m̃′ = k·m̃`이면 원래 스케일에서 `m′ − μ = k·(m − μ)`가 되어, 평균 레벨에서의 편차(dB)가 k배가 된다. 즉 다이나믹 레인지가 넓어진다.
단, 실제 gain은 VAE latent에서 곱해지고 디코더와 보코더를 거치므로 **측정으로 확인해야 하는 가설**이다.

> **코드 확인 결과 (2026-11-30, `docs/FINDINGS.md` F7):** 위의 "데이터셋 평균 μ·표준편차 s 정규화"는 사실과 다르다. 실제로는 log-mel을 `[ln 1e-5, ln 200]`로 clamp한 뒤 `[0,1]`로 고정 min-max 정규화하고, 디코딩 후 다시 `clamp(0,1)`한다. 따라서 gain의 중심은 고정된 중간값(log-mel −3.11)이고, 범위를 벗어난 값은 잘린다(오디오판 픽셀 포화). 이 사실을 반영해 `clip_low_ratio`, `clip_high_ratio` 지표를 추가했다.

### 1.3 이번 작업 범위 (1차 결과 발표용)
| Phase | 내용 | 산출물 |
|---|---|---|
| 0 | 환경 구축, CFG만으로 w 스윕 → 과포화 존재 확인 (RQ1) | 신호 통계 CSV, 그림 F1–F3 |
| 1 | APG 구현, 단위 테스트, sanity check, 내부 로깅, r 보정 | `src/guidance.py`, 테스트 통과 로그, 그림 F5 |
| 2-lite | 평가 세트 B로 CFG vs APG 비교 (RQ2 1차 답) | 비교 CSV, bootstrap 결과, 그림 F3–F7, `REPORT_1st.md` |

FAD/FD 같은 대규모 분포 지표(평가 세트 A)와 RQ3·RQ4는 **이번 범위가 아니다.** 사용자가 요청할 때만 진행한다.

> **예외 (사용자 승인, 2026-11-30):** 제안 발표 전 빠른 예비 실행은 `docs/DESKTOP_RUN.md`를 따른다. 프롬프트 8개 × seed 2개 × 9개 조건(CFG 스윕 + `perp_only` + `par_only`)이며, Phase 순서와 eval_B 요구에서 벗어나는 것을 승인받았다. 결과는 "예비 관찰"로만 쓰고 RQ 판정에는 쓰지 않는다.

---

## 2. 배경 사실

### 2.1 확정된 사실
- Auffusion 사용법: `from auffusion_pipeline import AuffusionPipeline`, `AuffusionPipeline.from_pretrained("auffusion/auffusion")`, 기본 `num_inference_steps=100`, `guidance_scale=7.5`, 출력은 16 kHz로 저장한다.
- 업스트림 요구 사항: `torch==2.0.1`, `diffusers==0.18.2`. Linux에서는 `libsndfile1`이 필요할 수 있다.
- Auffusion 구조(논문): SD 1.5의 VAE와 U-Net을 사용한다. ε-prediction이다. mel은 256 bins, n_fft 2048, window 1024, hop 160이다. 정규화된 mel을 1채널 이미지(256×1024)로 보고 3채널로 복제해 VAE에 넣는다. latent는 (4, 32, 128)이다. 보코더는 같은 mel 설정으로 재학습한 HiFi-GAN이다.
- 지난 연구 설정(재사용): PNDM 100 step, 4유형 × 6개 = 24 프롬프트, seed {42, 123, 2026}. 지표는 CLAP, AQAScore, Audiobox Aesthetics PQ다. 통계는 프롬프트별 seed 평균 → 쌍 차이 → 프롬프트 단위 bootstrap 95% CI.

### 2.2 반드시 코드로 확인하고 `docs/FINDINGS.md`에 기록할 것
작업 시작 시 아래를 확인하고, 각 항목에 **파일 경로와 줄 번호**를 함께 적는다.

| # | 확인 항목 | 왜 중요한가 | 가정이 틀리면 |
|---|---|---|---|
| F1 | `scheduler.config.prediction_type`이 `"epsilon"`인가 | ε → D 변환식이 달라진다 | 멈추고 보고 |
| F2 | 스케줄러 클래스와 `scheduler.timesteps` 전체 목록 (길이, 중복 여부) | PNDM은 첫 구간에 같은 timestep이 반복될 수 있다 | 기록 후 §7.5 정책 적용 |
| F3 | CFG 계산 위치와 `noise_pred.chunk(2)`의 순서 (uncond, text) | 순서가 반대면 결과가 뒤집힌다 | 순서에 맞게 구현 |
| F4 | 파이프라인이 `latents=` 인자를 받는가 | 같은 초기 latent 재사용 | 받지 않으면 래퍼로 주입 |
| F5 | latent 모양과 dtype (예상 `[B, 4, 32, 128]`) | 투영 차원 `[-1,-2,-3]` | 다르면 멈추고 보고 |
| F6 | VAE 디코딩 → mel 변환 → 보코더 경로, 보코더 직전 mel의 스케일 | 신호 통계를 정확한 지점에서 측정 | 기록 |
| F7 | mel 정규화에 쓰는 μ, s의 값과 위치 (스칼라인가, bin별인가) | 익스팬더 가설의 기준점 | 기록 |
| F8 | 실제 wav → mel 변환 함수의 위치 | 보코더 기준선(§6.3) | 기록 |
| F9 | `alphas_cumprod`의 dtype과 device | 수치 안정성 | 기록 |

---

## 3. 저장소 구조

```
.
├── CLAUDE.md                  # 이 문서
├── third_party/Auffusion/     # 업스트림 (읽기 전용, git submodule 또는 clone)
├── src/
│   ├── guidance.py            # CFG/APG 가이던스 함수, MomentumBuffer, project()
│   ├── pipeline_apg.py        # Auffusion 파이프라인 래퍼 (가이던스 교체, 로깅, mel 저장)
│   ├── latents.py             # 초기 latent 생성·저장·로드
│   ├── signal_metrics.py      # §8.1 신호 통계
│   ├── eval_standard.py       # §8.2 CLAP, AQAScore, Audiobox 래퍼
│   ├── stats.py               # 쌍 비교, bootstrap
│   └── plots.py               # 그림 F1–F7
├── configs/
│   ├── phase0_cfg_sweep.yaml
│   ├── phase1_sanity.yaml
│   ├── phase1_calib_r.yaml
│   └── phase2lite.yaml
├── prompts/
│   ├── eval_B.json            # 지난 연구 24개 프롬프트 (사용자 제공)
│   └── dev.json               # 개발용 8개 (eval_B와 겹치지 않게)
├── data/reference/            # 실제 오디오와 보코더 재합성본 (§6.3)
├── latents/                   # (prompt_id, seed)별 초기 latent .pt
├── runs/<run_id>/             # 생성물: wav, mel .npy, step 로그, meta.json
├── results/<run_id>/          # 지표 CSV, 통계 CSV, 그림
├── tests/                     # pytest
└── docs/
    ├── FINDINGS.md            # §2.2 확인 결과
    ├── DECISIONS.md           # 하이퍼파라미터와 정책 결정 기록
    └── REPORT_1st.md          # 1차 결과 보고서 (§9)
```

---

## 4. 환경 준비 (Phase 0의 첫 단계)

1. **업스트림 클론:** `third_party/Auffusion`에 클론하고 커밋 해시를 기록한다.
2. **가상환경:** 업스트림 고정 버전(`torch==2.0.1`, `diffusers==0.18.2`)을 우선 사용한다. CUDA 빌드가 GPU와 맞지 않으면 사용자에게 보고하고, 대안 버전을 쓸 경우 `DECISIONS.md`에 기록한다.
3. **분석용 패키지:** `numpy scipy pandas soundfile librosa pyloudnorm matplotlib pyyaml pytest`. 표준 지표 패키지는 §8.2를 참고한다.
4. **스모크 테스트:** README 예제 프롬프트 1개를 생성하고 wav를 저장한다. 생성 1개당 시간(초)과 GPU 메모리를 측정해 `FINDINGS.md`에 기록한다. **이 값으로 이후 모든 실행 시간을 예측한다.**
5. **§2.2 확인 항목 F1–F9를 모두 채운다.**
6. 완료 후 사용자에게 보고한다. 보고 내용은 환경 요약, F1–F9 결과, 생성 1개당 시간, Phase 0 예상 총 시간이다.

---

## 5. 공통 규약

### 5.1 초기 latent 고정
- 각 (prompt_id, seed)에 대해 `torch.Generator(device="cpu").manual_seed(seed)`로 latent를 만든다. 모양은 F5에서 확인한 것을 쓴다.
- latent에 `scheduler.init_noise_sigma`를 곱하는 위치가 파이프라인과 같아야 한다. 파이프라인 코드를 따라 한다.
- `latents/<prompt_id>__s<seed>.pt`로 저장하고, 모든 조건에서 이 파일을 로드해 `latents=`로 넘긴다.
- 배치로 생성할 때도 샘플마다 자기 latent를 쓴다. 배치 크기는 결과에 영향을 주면 안 된다.

### 5.2 실행 ID와 저장 형식
- `run_id = <phase>_<YYYYmmdd-HHMM>_<짧은설명>` (예: `p0_20261201-1430_cfgsweep`)
- 샘플 하나의 키: `<prompt_id>__s<seed>__<cond_id>`. cond_id 예: `cfg_w7.5`, `apg_w10_eta0_r7.5_b-0.5`
- 저장 항목:
  - `runs/<run_id>/wav/<key>.wav`: 16 kHz, mono, float32, 정규화나 리미팅 없이 그대로 저장
  - `runs/<run_id>/mel/<key>.npy`: 보코더 직전 mel (F6의 스케일 그대로) + 정규화 공간 값 `<key>__norm.npy`
  - `runs/<run_id>/steps/<key>.csv`: 스텝별 내부 로그 (§7.6)
  - `runs/<run_id>/meta.json`: config 전체, git 해시(본 저장소와 업스트림), 패키지 버전, GPU, 시작·종료 시각, 샘플 수, 실패 목록
- 이미 존재하는 파일은 건너뛰는 "재개(resume)" 기능을 둔다. 단, config 해시가 다르면 새 run_id를 쓴다.

### 5.3 정밀도
- 생성은 fp32를 기본으로 한다. 메모리 때문에 fp16을 쓰면 `DECISIONS.md`에 기록한다.
- 투영 계산은 APG 레퍼런스처럼 **float64**로 한다.
- sanity check(§7.7)는 반드시 fp32로 한다.

---

## 6. Phase 0 — CFG 스윕으로 과포화 존재 확인 (RQ1)

### 6.1 목적
APG 구현 전에, CFG의 w를 키울 때 Auffusion 출력이 실제 분포에서 멀어지는지 확인한다. 익스팬더 가설이 맞다면 다이나믹 레인지가 넓어지고, 노이즈 플로어가 낮아지고, mel 극단값 비율이 늘어나야 한다.

### 6.2 조건
| cond_id | 설정 |
|---|---|
| `nocfg` | 조건부 예측만 사용 (w = 1과 동일, uncond 분기 생략 가능) |
| `cfg_w{3,5,7.5,10,15}` | 표준 CFG |

- 프롬프트: `prompts/eval_B.json` (24개) × seed {42, 123, 2026} = 72 (프롬프트, seed)
- 총 생성 수: 72 × 6 = 432
- 실행 전 "생성 1개당 시간 × 432"를 보고한다.

### 6.3 실제 오디오 기준선 (reference)
신호 통계는 "작을수록 좋다"가 아니라 **실제 분포와의 거리**로 평가한다. 그래서 기준 분포가 필요하다.
- 소스: AudioCaps test 오디오 (사용자에게 경로를 요청한다). 최소 200클립, 가능하면 500클립.
- 처리: 16 kHz mono로 리샘플 → 10.24초에 맞춰 자르거나 패딩 → **F8의 mel 변환 → Auffusion 보코더로 재합성** → `data/reference/vocoded/`
- 원본도 `data/reference/raw/`에 보관한다. 보코더가 만드는 차이를 분리하기 위해 **비교 기준은 재합성본**이다.
- 기준 오디오를 아직 받지 못했으면 생성 실험은 먼저 진행한다. 기준선이 필요한 지표는 "보류"로 표시하고 w에 따른 **상대적 추세**만 보고한다.

### 6.4 측정
§8.1의 신호 통계를 모든 생성물과 기준선에 대해 계산한다. 결과는 `results/<run_id>/signal_metrics.csv`에 저장한다(행 = 샘플, 열 = 지표).

### 6.5 완료 기준
- [ ] 432개 생성, 실패 0개 (또는 실패 목록 보고)
- [ ] `signal_metrics.csv` 생성
- [ ] 그림 F1, F2, F3(CFG만) 생성
- [ ] `REPORT_1st.md`의 Phase 0 절 작성: w에 따라 각 지표가 어떻게 변했는지, 기준선 대비 거리, 가설과 맞는지 여부
- [ ] 사용자에게 보고하고 Phase 1 진행 승인 받기

---

## 7. Phase 1 — APG 구현

### 7.1 수학 명세
기호: D_c = D(z_t, t, y), D_u = D(z_t, t, ∅), w = guidance scale.

```
ΔD      = D_c − D_u
(모멘텀)   b ← ΔD + β·b ;  ΔD ← b                     # β = None 이면 생략
(크기제한) ΔD ← ΔD · min(1, r / ‖ΔD‖₂)                 # r = None 이면 생략 (r = ∞)
(투영)     u = D_c / ‖D_c‖₂
          ΔD∥ = ⟨ΔD, u⟩ · u ;  ΔD⊥ = ΔD − ΔD∥
update  = ΔD⊥ + η·ΔD∥
D_guided = D_c + (w − 1) · update
```
- 노름과 내적은 **샘플마다 (C, H, W) 전체**에 대해 계산한다: `dim=[-1, -2, -3]`.
- 적용 순서는 레퍼런스 코드와 같다: **모멘텀 → 크기 제한 → 투영**.
- η = 1, β = None, r = None이면 `D_guided = D_u + w·(D_c − D_u)`로 표준 CFG와 수학적으로 같다.

### 7.2 레퍼런스 코드 (APG 논문 Algorithm 1, 그대로 옮김)
```python
class MomentumBuffer:
    def __init__(self, momentum: float):
        self.momentum = momentum
        self.running_average = 0

    def update(self, update_value: torch.Tensor):
        new_average = self.momentum * self.running_average
        self.running_average = update_value + new_average


def project(v0: torch.Tensor, v1: torch.Tensor):  # [B, C, H, W]
    dtype = v0.dtype
    v0, v1 = v0.double(), v1.double()
    v1 = torch.nn.functional.normalize(v1, dim=[-1, -2, -3])
    v0_parallel = (v0 * v1).sum(dim=[-1, -2, -3], keepdim=True) * v1
    v0_orthogonal = v0 - v0_parallel
    return v0_parallel.to(dtype), v0_orthogonal.to(dtype)


def adaptive_projected_guidance(pred_cond, pred_uncond, guidance_scale,
                                momentum_buffer=None, eta=1.0, norm_threshold=0.0):
    diff = pred_cond - pred_uncond
    if momentum_buffer is not None:
        momentum_buffer.update(diff)
        diff = momentum_buffer.running_average
    if norm_threshold > 0:
        ones = torch.ones_like(diff)
        diff_norm = diff.norm(p=2, dim=[-1, -2, -3], keepdim=True)
        scale_factor = torch.minimum(ones, norm_threshold / diff_norm)
        diff = diff * scale_factor
    diff_parallel, diff_orthogonal = project(diff, pred_cond)
    normalized_update = diff_orthogonal + eta * diff_parallel
    pred_guided = pred_cond + (guidance_scale - 1) * normalized_update
    return pred_guided
```
`pred_cond`와 `pred_uncond`는 **ε가 아니라 D(x̂₀) 공간의 값**이어야 한다(APG 논문 Figure 12: ε 공간에서 투영하면 효과가 거의 없다).

### 7.3 `src/guidance.py` 인터페이스
레퍼런스를 감싸서 실험 조건을 모두 표현할 수 있게 일반화한다.
```python
def guide_x0(d_cond, d_uncond, w, *, mode, eta=0.0, r=None, beta=None,
             buffer=None, log=None) -> torch.Tensor:
    """
    mode:
      "cfg"       : d_uncond + w * (d_cond - d_uncond)
      "apg"       : §7.1 그대로 (eta, r, beta 사용)
      "par_only"  : 업데이트 = ΔD∥ 만 (모멘텀·크기제한 없음)
      "perp_only" : 업데이트 = ΔD⊥ 만 (모멘텀·크기제한 없음)
    log: dict를 넘기면 §7.6의 스텝 통계를 채운다.
    """
```
- `mode="apg", eta=1, r=None, beta=None`은 `mode="cfg"`와 같은 결과를 내야 한다(§7.7 T1).
- 투영 기준점은 원점이다. RQ3용 `ref_point` 인자는 **이번 범위에서 만들지 않는다.**

### 7.4 ε ↔ D 변환 (F1이 epsilon일 때만 유효)
```
ᾱ_t = scheduler.alphas_cumprod[t]     # F9에서 dtype·device 확인
α_t = sqrt(ᾱ_t),  σ_t = sqrt(1 − ᾱ_t)
D   = (z_t − σ_t · ε) / α_t
ε   = (z_t − α_t · D) / σ_t
```
- 조건부와 무조건부 ε를 각각 D로 바꾸고 → `guide_x0` → 결과 D를 다시 ε로 바꿔 스케줄러의 `step()`에 넘긴다.
- 변환은 float64로 한다. α_t가 작은 초기 스텝에서 D 값이 커지므로, 첫 5스텝의 ‖D_c‖와 NaN 여부를 로그에서 확인한다.
- 단위 테스트 T3(§7.7)로 왕복 변환 오차를 확인한다.

### 7.5 PNDM과 모멘텀 정책
- F2에서 `scheduler.timesteps`에 연속 중복 timestep이 있으면, 같은 t에서 모델이 두 번 호출된다.
- **기본 정책:** 레퍼런스 구현처럼 **모델 호출마다 모멘텀을 갱신**한다. `DECISIONS.md`에 기록한다.
- 버퍼는 **샘플 생성마다 새로 만든다.** 이전 프롬프트의 버퍼를 재사용하지 않는다.
- 대안 정책(중복 t에서는 갱신하지 않음)은 2차 ablation 후보로만 기록하고 이번에는 구현하지 않는다.

### 7.6 스텝별 내부 로그 (`runs/<run_id>/steps/<key>.csv`)
모델 호출마다 한 행씩, 샘플별로 기록한다.

| 열 | 정의 |
|---|---|
| `call_idx`, `t` | 호출 순번, timestep |
| `norm_dc` | ‖D_c‖₂ |
| `norm_diff_raw` | 모멘텀·크기제한 전 ‖ΔD‖₂ |
| `norm_diff` | 모멘텀·크기제한 후 ‖ΔD‖₂ |
| `c` | ⟨ΔD, D_c⟩ / ⟨D_c, D_c⟩ (모멘텀·크기제한 후 ΔD 기준) |
| `cos` | ⟨ΔD, D_c⟩ / (‖ΔD‖·‖D_c‖) |
| `par_ratio` | ‖ΔD∥‖ / ‖ΔD‖ |
| `eff_gain` | 1 + (w − 1)·η_eff·c   (cfg: η_eff = 1, apg: η_eff = η, perp_only: 0, par_only: 1) |
| `clipped` | 크기 제한이 작동했는지 (0/1) |

### 7.7 테스트 (pytest, `tests/`) — 모두 통과해야 Phase 2-lite로 간다
- **T1 CFG 동치:** 무작위 텐서에서 `guide_x0(mode="apg", eta=1, r=None, beta=None)`와 `mode="cfg"`의 최대 절대 오차가 1e-6 미만이어야 한다(fp32).
- **T2 직교성:** `perp_only` 업데이트와 D_c의 샘플별 내적이 0이어야 한다(상대 오차 1e-8 미만, float64).
- **T3 왕복 변환:** 실제 `alphas_cumprod`의 모든 t에서 ε → D → ε 상대 오차가 1e-5 미만이어야 한다.
- **T4 크기 제한:** r이 주어지면 모든 샘플의 ‖ΔD‖가 r + 1e-6 이하여야 하고, ‖ΔD‖ < r인 샘플은 변하지 않아야 한다.
- **T5 모멘텀:** β = 0이면 모멘텀이 없는 경우와 같아야 한다. 두 번 호출했을 때 버퍼 값이 손으로 계산한 값과 같아야 한다.
- **T6 배치 독립성:** 배치 크기 1과 4에서 같은 샘플의 결과가 같아야 한다.
- **T7 엔드투엔드 sanity:** 실제 파이프라인에서 같은 latent로 `cfg_w7.5`와 `apg(eta=1, r=None, beta=None, w=7.5)`를 생성한다. 최종 latent의 최대 절대 오차가 1e-4 미만이어야 한다(fp32). 실패하면 멈추고 보고한다.

### 7.8 r 보정
1. `prompts/dev.json` 8개 × seed 2개로 `cfg_w{7.5,10,15}`를 생성하면서 `norm_diff_raw`를 기록한다.
2. w별로 전체 스텝의 `norm_diff_raw` 평균, 중앙값, 10/90 백분위를 `results/<run_id>/r_calib.csv`에 저장한다.
3. APG 논문 권장(“추론 중 ‖ΔD‖의 평균과 비슷한 값”)에 따라 **r* = 평균값**을 기본으로 정한다.
4. dev 세트에서 r ∈ {0.5·r*, r*, 2·r*} × β ∈ {−0.25, −0.5, −0.75}를 w = 10에서만 빠르게 비교한다. 지표는 §8.1의 신호 통계와 CLAP이다. 최종 (r, β)를 `DECISIONS.md`에 근거와 함께 기록한다.
5. 참고: APG 논문 Table 10에서 SD 2.1(w = 10)은 r = 7.5, β = −0.75, SDXL(w = 15)은 r = 15, β = −0.5였다. 단 latent 스케일이 다르므로 **그대로 쓰지 않는다.**

### 7.9 완료 기준
- [ ] T1–T7 통과 로그 저장
- [ ] `r_calib.csv`, `DECISIONS.md`에 (r, β) 결정과 근거
- [ ] 그림 F5 (스텝별 `par_ratio`, `cos`, `norm_diff_raw`; CFG w = 7.5, 10)
- [ ] 사용자에게 보고

---

## 8. 지표 정의

### 8.1 신호 통계 (`src/signal_metrics.py`)
공통: sr = 16000, STFT n_fft = 2048, win_length = 1024, hop = 160, Hann 창. Auffusion mel 설정과 같다.

| 이름 | 정의 |
|---|---|
| `peak_dbfs` | 20·log10(max\|x\|) |
| `clip_ratio` | mean(\|x\| ≥ 0.999) |
| `rms_dbfs` | 20·log10(전체 RMS) |
| `crest_db` | peak_dbfs − rms_dbfs |
| `lufs` | `pyloudnorm.Meter(16000).integrated_loudness(x)` |
| `frame_db` | 프레임별 20·log10(RMS + 1e-10), 프레임 = win 1024 / hop 160 |
| `dyn_range_db` | P95(frame_db) − P5(frame_db) |
| `noise_floor_db` | P10(frame_db) |
| `band_db[k]` | 평균 파워 스펙트럼(LTAS)에서 대역 k의 에너지 비율을 dB로: 10·log10(대역 파워 합 / 전체 파워 합). 대역: [0,250), [250,1000), [1000,2000), [2000,4000), [4000,8000] Hz |
| `centroid_hz` | librosa spectral_centroid의 시간 평균 |
| `flatness` | librosa spectral_flatness의 시간 평균 |
| `contrast_db` | librosa spectral_contrast의 대역·시간 평균 |
| `mel_std` | 정규화 mel(`__norm.npy`)의 표준편차 |
| `mel_mean` | 정규화 mel의 평균 |
| `mel_extreme_ratio` | 정규화 mel 값 중 기준선 풀링 분포의 [P1, P99] 밖에 있는 비율 (기준선 자체는 약 2%) |

- 기준선 대비 거리: 지표마다 생성 샘플 분포와 기준선 분포의 `scipy.stats.wasserstein_distance`를 계산해 `results/<run_id>/dist_to_ref.csv`에 저장한다.
- 정규화 mel 값의 KDE용 풀링은 샘플당 무작위 20,000개 값으로 하고, 추출 seed는 0으로 고정한다.

### 8.2 표준 T2A 지표 (`src/eval_standard.py`)
- **CLAP, AQAScore:** 지난 연구의 평가 코드를 그대로 사용한다(사용자에게 받는다). 받기 전에는 구현하지 않는다.
- **Audiobox Aesthetics:** `audiobox-aesthetics` 패키지로 **PQ, PC, CE, CU 네 축**을 모두 기록한다.
- **FAD/FD/KL:** 이번 범위가 아니다. 나중에 `audioldm_eval` 또는 `fadtk`를 사용한다.

### 8.3 통계 (`src/stats.py`)
1. 프롬프트별로 seed 평균을 낸다.
2. 비교 쌍마다 Δ = (비교 조건) − (기준 조건)을 프롬프트별로 계산한다. 기본 비교는 `APG(w)` − `CFG(w)`, 같은 w끼리다.
3. 프롬프트 단위 bootstrap: 10,000회 재표집, `numpy.random.default_rng(0)`, 백분위 95% CI.
4. 보고: 평균 Δ, 95% CI, n(프롬프트 수). 전체와 프롬프트 유형(4개)별로 각각 계산한다.
5. 신호 통계는 Δ 외에 "기준선까지 거리"의 변화도 보고한다(작아지면 개선).

---

## 9. Phase 2-lite — 1차 결과 실험 (RQ2 1차 답)

### 9.1 조건 행렬
| 그룹 | cond_id | w |
|---|---|---|
| 기준 | `nocfg` | 1 |
| CFG | `cfg_w{w}` | 5, 7.5, 10, 15 |
| APG 전체 | `apg_w{w}_eta0_r{r*}_b{β*}` | 5, 7.5, 10, 15 |
| 투영만 | `perp_only_w{w}` | 7.5, 10, 15 |
| 평행만 | `par_only_w{w}` | 7.5, 10 |

- 프롬프트: `eval_B.json` 24개 × seed {42, 123, 2026}
- 총 생성 수: 72 × 14 = 1,008. Phase 0에서 이미 만든 `nocfg`, `cfg_w*` 결과는 같은 latent·config라면 재사용한다(config 해시 확인).
- 실행 전에 예상 시간을 보고하고 승인을 받는다.

### 9.2 측정
- 모든 생성물에 §8.1 신호 통계와 §8.2 표준 지표(받은 경우)를 계산한다.
- 스텝 로그는 모든 조건에서 저장한다.

### 9.3 그림 (`src/plots.py`, 모두 `results/<run_id>/figs/`, PNG와 PDF)
| ID | 내용 |
|---|---|
| F1 | w에 따른 `mel_extreme_ratio`, `mel_std` (CFG, APG). 기준선 값은 수평 띠로 표시 |
| F2 | 정규화 mel 값 KDE: 기준선, CFG w = 3/7.5/15, APG w = 15 |
| F3 | w에 따른 `dyn_range_db`, `noise_floor_db`, `peak_dbfs` (CFG vs APG, 평균 ± 95% CI) |
| F4 | EQ 차이 곡선: 5개 대역의 `band_db`, 기준선 대비 차이 (CFG, APG, w = 10) |
| F5 | 스텝별 `par_ratio`, `cos`, `norm_diff_raw` (CFG w = 7.5, 10) |
| F6 | mel 이미지 격자: 같은 프롬프트·seed에서 nocfg / cfg / par_only / perp_only / apg (w = 10). 프롬프트는 유형별 1개씩 4행. 색 범위는 모든 칸에서 같게 고정 |
| F7 | 정렬 안전성: ΔCLAP, ΔAQAScore (APG − CFG)의 w별 평균과 95% CI |

- 표준 지표가 없으면 F7은 "보류"로 둔다.
- 모든 그림은 CSV에서 다시 그릴 수 있어야 한다. 하드코딩한 숫자를 쓰지 않는다.

### 9.4 듣기 샘플
- F6과 같은 프롬프트·seed로 `cfg_w10`과 `apg_w10` wav를 `results/<run_id>/listen/`에 복사한다.
- **LUFS를 −23으로 맞춘 사본**도 함께 만든다(`*_lufs-23.wav`). 듣기 비교는 이 사본으로 한다.

---

## 10. `docs/REPORT_1st.md` 템플릿
```
# 1차 결과 보고 (작성일, run_id 목록)
## 요약 (3줄 이내, 숫자 포함)
## 설정 (모델·체크포인트, 스케줄러, 스텝, 조건 행렬, 프롬프트·seed 수, (r, β)와 근거)
## Phase 0: CFG에서 과포화가 나타나는가 (F1–F3, 표)
## Phase 1: 구현 검증 (T1–T7 결과, 내부 로그 F5에서 관찰한 점)
## Phase 2-lite: CFG vs APG (Δ와 95% CI 표, F1–F4, F6, F7)
## 가설 판정 (익스팬더 가설, RQ1, RQ2 각각: 지지 / 기각 / 판단 보류 + 근거)
## 이슈와 한계 (실패, 이상값, 보류 항목, 가정 위반)
## 다음 단계 제안
```
- "지지"나 "기각"은 CI가 0을 포함하지 않을 때만 쓴다. 그렇지 않으면 "판단 보류"로 쓴다.

---

## 11. 멈추고 사용자에게 물어야 하는 경우
- §2.2 확인 결과가 이 문서의 가정과 다를 때 (특히 F1, F3, F5)
- T1–T7 중 하나라도 실패했을 때
- 예상 실행 시간이 3 GPU-시간을 넘을 때
- NaN 또는 inf가 나오거나, 생성 실패가 5%를 넘을 때
- 업스트림 고정 버전으로 설치가 안 될 때
- 이 문서에 정의되지 않은 지표나 조건을 추가해야 할 것 같을 때
- 결과가 가설과 반대로 나왔을 때 (해석하지 말고 먼저 보고한다)

## 12. 사용자에게 받아야 하는 것 (없으면 해당 단계는 "보류")
- [ ] `prompts/eval_B.json`: 지난 연구의 24개 프롬프트와 유형 라벨 (스키마: `[{"id": "...", "type": "single_discrete|single_continuous|two_discrete|fg_bg", "text": "..."}]`)
- [ ] 지난 연구에서 쓴 Auffusion 체크포인트 이름 (`auffusion/auffusion`인지 확인)
- [ ] 지난 연구의 CLAP, AQAScore, Audiobox 평가 코드
- [ ] AudioCaps test 오디오 경로 (기준선용)
- [ ] GPU 종류와 사용 가능한 시간
- [ ] `prompts/dev.json`을 AudioCaps 캡션에서 골라도 되는지 (유형별 2개, eval_B와 겹치지 않게)

## 13. 하지 말 것
- 이 문서에 없는 하이퍼파라미터 탐색을 임의로 늘리지 않는다.
- 생성 wav를 정규화, 리미팅, 리샘플한 뒤 신호 통계를 계산하지 않는다(듣기용 사본만 예외).
- 결과가 기대와 다르다는 이유로 조건, 프롬프트, seed를 바꾸지 않는다.
- 업스트림 파이프라인 파일을 직접 고치지 않는다.
- ε 공간에서 투영하지 않는다.
- 보고서에 CSV로 확인되지 않은 수치를 쓰지 않는다.
