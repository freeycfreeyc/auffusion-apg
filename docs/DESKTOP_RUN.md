# 데스크탑(RTX 2080) 실행 안내 — 발표 전 빠른 예비 실험

목표: 내일 발표에 넣을 **예비 관찰** 그림 3–4장과 듣기 샘플을 만든다. 주장이 아니라 "n = 8 프롬프트 예비 관찰"로 표시한다.

| 순서 | 작업 | 예상 시간 | 통과 기준 |
|---|---|---|---|
| 1 | 저장소·환경 준비 | 30–60분 (다운로드 포함) | `torch.cuda.is_available() == True` |
| 2 | 단위 테스트 | 1분 | `7 passed` |
| 3 | 스모크 테스트 (fp16, fp32) | 각 2–5분 | wav 생성, `seconds_per_sample` 기록 |
| 4 | T7 sanity check (fp32) | 약 3–5분 | `T7 PASSED` |
| 5 | 본 실행 (144개) | fp16 기준 30–60분 (추정) | 실패 0개 |
| 6 | 분석 → 결과 push | 5분 | `results/<run_id>/figs/*.png` |

**중단 기준:** 4번 T7이 실패하면 5번으로 넘어가지 않는다. `results/sanity/t7.json`만 push해서 공유한다.
**시간 마감:** 오늘 밤 정한 시각까지 5번이 시작되지 않으면 결과 없이 발표 구체화로 전환한다.

---

## 1. 저장소와 환경

```bash
# (Windows는 "Anaconda Prompt", Linux는 터미널. 명령은 같다)
git clone https://github.com/freeycfreeyc/auffusion-apg.git
cd auffusion-apg

# 업스트림 Auffusion (읽기 전용, 커밋 고정)
git clone https://github.com/happylittlecat2333/Auffusion third_party/Auffusion
git -C third_party/Auffusion checkout f44233d1d0f6444653606b6189e090e999d79656

# 가상환경 (Python 3.10)
conda create -n apg python=3.10 -y
conda activate apg

# torch는 CUDA 빌드로 먼저 설치 (RTX 2080 = Turing, cu118 사용)
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r environment/requirements.txt

# 확인
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
- 비공개 저장소라서 clone할 때 GitHub 로그인이 필요하다. `gh auth login`을 쓰거나, 비밀번호 대신 Personal Access Token을 입력한다.
- Linux에서 `soundfile` 에러가 나면 `sudo apt-get install libsndfile1`을 실행한다.
- 체크포인트(약 4–5 GB)는 처음 실행할 때 자동으로 받는다. 미리 받아 두려면 다음을 실행한다:
  `python -c "from huggingface_hub import snapshot_download; snapshot_download('auffusion/auffusion')"`

## 2. 단위 테스트 (T1–T6)
```bash
python -m pytest -q
```
→ `7 passed`가 나와야 한다.

## 3. 스모크 테스트
```bash
python scripts/smoke_test.py --dtype fp16
python scripts/smoke_test.py --dtype fp32
```
- 결과는 `results/smoke/smoke_fp16.json`과 `smoke_fp32.json`에 저장된다. 생성 1개당 시간, GPU 메모리, F1·F2 확인값, 첫 5스텝 로그가 들어 있다.
- 마지막 줄의 `[estimate] quick run 144 samples ~= N min`을 보고 5번 규모를 정한다.
- `smoke_fp16.wav`를 한 번 들어 보고 새 소리가 나는지 확인한다.

## 4. T7 sanity check (반드시 fp32)
```bash
python scripts/sanity_t7.py
```
- 같은 초기 노이즈로 세 가지를 생성해 최종 latent를 비교한다: ① 원본 파이프라인 CFG, ② 우리 래퍼 CFG, ③ 우리 래퍼 APG(η=1, 제한·모멘텀 없음). 오차가 1e-4 미만이면 통과다.
- `T7 PASSED`가 나와야 5번으로 간다. 실패하면 멈추고 `results/sanity/t7.json`을 push한다.

## 5. 본 실행
```bash
python scripts/run_quick.py --dtype fp16
```
- 기본값: 프롬프트 8개(`prompts/quick.json`, 유형별 2개) × seed {42, 123} × 9개 조건 = **144개**

  | 조건 | 의미 |
  |---|---|
  | `nocfg` | w = 1 (가이던스 없음) |
  | `cfg_w3`, `cfg_w5`, `cfg_w7.5`, `cfg_w10`, `cfg_w15` | 표준 CFG 스윕 |
  | `perp_only_w10`, `perp_only_w15` | **APG 핵심(직교 투영만, η = 0, 크기 제한·모멘텀 없음)** |
  | `par_only_w10` | 평행 성분만 (과포화가 여기서 오는지 확인) |

- seed 42를 모든 조건에 대해 먼저 끝내고 seed 123으로 넘어간다. 중간에 멈춰도 seed 42 결과는 그대로 쓸 수 있다.
- 시간이 부족하면(스모크 추정이 60분을 넘으면) `--seeds 42`를 붙여 72개만 생성한다.
- 시작할 때 출력되는 `run_id`를 기록해 둔다. 중단된 뒤 다시 실행하려면 `--run_id <같은 id>`를 붙인다. 이미 만든 샘플은 건너뛴다.
- 지난 연구의 eval_B 프롬프트를 쓰고 싶으면, 같은 형식(`id`, `type`, `text`)으로 유형별 2개씩 `prompts/quick.json`에 넣는다. 반드시 **실행 전에** 바꾼다.

## 6. 분석과 결과 공유
```bash
python scripts/analyze_quick.py --run_id <run_id>
git add results/
git commit -m "Add quick pilot results (<run_id>)"
git push
```
`results/<run_id>/`에 생성되는 것:
- `signal_metrics.csv` (샘플별 지표), `condition_means.csv`, `stats.csv` (프롬프트 단위 쌍 비교 + bootstrap 95% CI), `step_summary.csv`
- `figs/F_trend` (w에 따른 신호 통계), `F_steps` (CFG 내부의 평행 성분), `F_mel_grid` (mel 비교), `F_mel_hist` (clamp 경계로 몰리는 분포)
- `listen/` (유형별 1개 × 6개 조건, 원본과 LUFS −23 맞춤본)

`runs/`(wav·mel 원본)와 `latents/`는 용량 때문에 push하지 않는다(`.gitignore`). 결과를 push해 주면 맥북에서 바로 슬라이드로 옮긴다.

## 문제 해결
| 증상 | 조치 |
|---|---|
| `CUDA out of memory` (fp32) | 다른 GPU 프로그램을 종료한다. fp32는 3·4번에서만 쓴다 |
| `cannot import name ... from huggingface_hub` | `pip install huggingface_hub==0.16.4`로 버전을 맞춘다 |
| `T7 FAILED` | 진행하지 않는다. `results/sanity/t7.json`을 공유한다 |
| 생성 중 `non-finite guided eps` | `meta.json`의 `failures`에 기록되고 실행은 계속된다. 실패가 5%를 넘으면 공유한다 |
