# Auffusion × APG: Text-to-Audio 과포화 분석

Auffusion(텍스트→오디오, SD 1.5 기반 mel 이미지 확산 모델)에서 CFG의 guidance scale w를 키울 때 생기는 과포화를 정의·측정하고, 학습 없이 Adaptive Projected Guidance(APG, Sadat et al., ICLR 2025)로 정렬–품질 trade-off를 완화할 수 있는지 검증한다.

- 실행 매뉴얼: [`CLAUDE.md`](CLAUDE.md)
- **데스크탑 실행 안내: [`docs/DESKTOP_RUN.md`](docs/DESKTOP_RUN.md)**
- 코드로 확인한 사실: [`docs/FINDINGS.md`](docs/FINDINGS.md)
- 예비 실험 전체 계획: [`docs/PILOT_PLAN.md`](docs/PILOT_PLAN.md)
- 제안 발표 자료: `APG를 활용한 Text-to-Audio 과포화 분석 연구 제안.pdf`

## 구조
```
src/guidance.py        CFG / APG / 성분 분리 가이던스 (D 공간, float64)
src/pipeline_apg.py    Auffusion 래퍼 (업스트림 수정 없음), 스텝 로그, clamp 전 mel 저장
src/signal_metrics.py  신호 통계 + mel clamp 비율
scripts/               smoke_test, sanity_t7, run_quick, analyze_quick
tests/                 T1–T6 단위 테스트
prompts/quick.json     빠른 실행용 8개 프롬프트 (유형별 2개)
results/               지표 CSV, 그림, 듣기 샘플 (커밋 대상)
```
