# TrajAI-Defense

탄도 궤적·탄착점 예측 알고리즘 비교·평가 플랫폼 (칼만 필터 · 물리 제약 신경망).
방공 M&S 분석가가 조건을 골라 레이더 트랙을 만들고, 같은 트랙에 EKF·UKF·LSTM/Transformer·PINN을 실행해
탄착점(IP) 오차, CEP, 계산 시간, 위협 등급을 같은 지표와 통계 검정으로 비교합니다.
신경망은 연소 종료 후 비행의 앞 5~15% 관측만으로 잔여 궤적, IP, 탄착 시각(ToT), CEP를 추론합니다.

- **기술 문서 / 프로젝트 페이지:** https://ljw22112.github.io/TrajAI-Defense/
- **3D 결과 뷰어:** https://ljw22112.github.io/TrajAI-Defense/prototype/viewer.html
- **공개 벤치마크:** https://github.com/ljw22112/TrajAI-Defense/releases/tag/benchmark-v2
- **발표·시연 영상(8분 49초, 내레이션·자막):** [docs/demo/프로젝트시연영상_23012146이정원.mp4](docs/demo/프로젝트시연영상_23012146이정원.mp4) · **대본·예상 질문:** [docs/demo/발표_시연_대본.md](docs/demo/발표_시연_대본.md)

**기획서 피드백 대응.** 기획서 평가에서 지적받은 문제 정의·수요 근거·범위·일정을 결과물에서 측정 가능한 형태로 바꿨습니다. 대응표와 증거는 프로젝트 페이지 첫 화면의 "기획서 피드백 대응과 달성 요약"에 있고, 사전에 정한 평가 기준 5개(지연 p99 5.3 ms, 탄착점 RMSE 686 m로 EKF의 0.92배, CEP<sub>50</sub> 포함률 0.50, 물리 잔차 −73~76%, 분포 밖 99.8% 감지)를 모두 충족합니다.

## 풀스택 운용 콘솔

연구 코드를 감싼 웹 애플리케이션입니다 (풀스택 프로그래밍 과제).

- **프론트엔드** `web/`: React 18 + TypeScript (strict) + Vite + TanStack Query. 대시보드(교전 우선순위, 위협 알림), 시나리오 생성(표준·일자 기상·**기온·습도·기압·바람·날씨 직접 설정**), 발사체 유형 선택, 상세·비행 재생(환경 변화 타임라인, 추정기 예측 겹치기, 바람 표류), 실시간 재생(WebSocket, PINN 예측 갱신), 환경·센서 분석(기상 영향·자료 지연·센서 조건·환경 민감도), 다표적 교전 타임라인, 시나리오 비교, PDF 저장, 화면 테마(라이트·다크·밀리터리), 자산 CRUD, 모델 레지스트리, 사용자·감사 로그
- **백엔드** `server/`: FastAPI + Pydantic v2. REST 38개(health 제외) + WebSocket 2개, JWT 인증과 로그인 실패 제한, 추정 결과 CSV 내보내기, viewer / analyst / admin 역할, 감사 로그, OpenAPI 문서 `/api/docs`
- **데이터베이스**: PostgreSQL 16 (개발·테스트는 SQLite), SQLAlchemy 2.0, Alembic 마이그레이션, 11개 테이블
- **정적 데모**: https://ljw22112.github.io/TrajAI-Defense/app/ (실제 서버 스냅샷, 읽기 전용)
- **설계 문서**: [docs/architecture.md](docs/architecture.md) (구성도, ERD, 시퀀스, 보안, 테스트 전략)

```bash
# 로컬 (SQLite)
pip install -r server/requirements.txt
cd server && uvicorn app.main:app --reload       # API + 문서: http://127.0.0.1:8000/api/docs
cd web && npm ci && npm run dev                   # 콘솔: http://127.0.0.1:5173  (admin@trajai.dev / admin1234)
# (한 포트로 쓰려면 web에서 npm run build를 먼저 하고 서버를 시작: SPA를 http://127.0.0.1:8000/ 에서 서빙)

# PostgreSQL + 단일 컨테이너 (운영 모드: 기본 비밀값이면 시작하지 않음, /api/docs 숨김)
export TRAJAI_JWT_SECRET=$(openssl rand -hex 32) POSTGRES_PASSWORD=$(openssl rand -hex 16)
export TRAJAI_ADMIN_PASSWORD='12자 이상 직접 정한 값'
docker compose up --build                         # http://127.0.0.1:8000
# 데모 데이터 (기상 제공자의 요청 제한에 걸리면 65초 기다렸다 다시 시도하므로 몇 분 걸릴 수 있음)
python server/scripts/seed_demo.py --base http://127.0.0.1:8000

# 테스트
python -m pytest -q tests server/tests            # 코어 22 + API·보안 37
cd web && npm test                                # 프론트엔드 11
E2E_BASE=http://127.0.0.1:8000 python -m pytest e2e   # Playwright 13 (서버 실행 + seed_demo.py 필요, 만든 데이터는 끝나고 삭제)
```

## 구성

| 경로 | 내용 |
|---|---|
| `index.html` | 기술 문서. 브라우저에서 실시간 계산하는 7-상태 EKF + Monte Carlo 시연, 실험 결과(§9) |
| `trajai/physics.py` | 3-DOF 점질량, RK4, g(h), USSA-1976 음속, 마하수 의존 C_D(M), 배치 벡터화 |
| `trajai/radar.py` | 거리·방위각·고각 측정 잡음, ENU 변환, 측정 야코비안 |
| `trajai/dataset.py` | Monte Carlo 합성 데이터셋 (ID / OOD / 고잡음 / 잡음 증강 분할) |
| `trajai/filters.py` | 배치 EKF / UKF (극좌표 측정, Joseph 갱신, NIS), Monte Carlo 탄착 분산 전파 |
| `trajai/features.py` | Savitzky–Golay 기반 12개 시계열 특징, EKF 사후 전역 특징 |
| `trajai/model.py` | Transformer / Bi-LSTM 인코더, 연속시간 디코더, autograd 물리 잔차, 하이브리드 |
| `trajai/threat.py` | 가상 보호 자산 대비 탄착 확률, 위협 등급 1–5, 교전 고도 창과 PIP |
| `scripts/` | 데이터 생성, 전처리, 학습, 평가, ONNX 변환·지연 측정, 그림, 사이트 결과 생성 |
| `tests/` | 물리·레이더·필터·위협 평가 단위 테스트 (GitHub Actions) |
| `results/`, `figures/` | 평가 지표(`metrics.json`), 지연(`latency.json`), 그림 |
| `server/` | FastAPI 앱, Alembic 마이그레이션, API 테스트, 시드·데모 내보내기 스크립트 |
| `web/` | React + TypeScript 운용 콘솔 |
| `app/` | 정적 데모 빌드 (GitHub Pages) |
| `e2e/` | Playwright 종단 간 테스트 |
| `prototype/viewer.html` | 시험 케이스의 궤적·예측·CEP·위협 평가 Three.js 뷰어 |
| `legacy/` | 초기 프로토타입 코드 (Euler 생성기, 1-step PINN) |
| `docs/` | AI 서비스 컨셉 정의서, 프로젝트 기획서, 사용자 검증 키트(`user-study.md`), 아키텍처 |
| `benchmark_src/`, `scripts/export_benchmark.py` | 공개 벤치마크 TrajAI-Bench (시험 분할 5종, Stone Soup CSV, 채점기, 리더보드). 내려받기: [릴리스 benchmark-v1](https://github.com/ljw22112/TrajAI-Defense/releases/tag/benchmark-v2) |
| `server/tests/test_security.py`, `.github/workflows/codeql.yml` | 보안 테스트 12개, CodeQL·pip-audit·npm audit·bandit·gitleaks (기술 문서 §12.3) |

## 재현

```bash
pip install -r requirements.txt
python scripts/make_dataset.py                 # data/ (train 20k, val 2k, test 5종 × 1k), 약 2분
python scripts/prepare.py                      # 특징 추출 + EKF/UKF baseline
python scripts/train.py --name pinn_tf_hybrid --encoder transformer --lambda-p 1.0 --hybrid --steps 1500
python scripts/evaluate.py pinn_tf_hybrid      # results/metrics.json
python scripts/export_onnx.py pinn_tf_hybrid   # export/*.onnx, results/latency.json
python scripts/make_figures.py
python -m pytest -q tests
# LSTM vs PINN (§9.11): train-lstm 브랜치에 push하면 .github/workflows/train-lstm.yml이 학습·평가·커밋
python scripts/lstm_compare.py && python scripts/site_lstm.py
```

## 결과 요약 (CPU, 시험 분할별 1,000개 궤적의 중앙값)

**v2: 잡음 증강 학습, 4,500 step** (IP 오차)

| 모델 | ID 10% | ID 15% | 고잡음 | OOD | 물리 잔차 (ID 10%) |
|---|---|---|---|---|---|
| EKF + MC | 340 m | 225 m | 629 m | 438 m | — |
| UKF + MC | 303 m | 212 m | 608 m | 357 m | — |
| Transformer (data only, v2) | 794 m | 615 m | 1,596 m | 18,081 m | 0.40 g |
| PINN-Transformer (v2) | 733 m | 645 m | 1,704 m | 14,224 m | 0.10 g |
| Bi-LSTM (data only, v2) | 668 m | 587 m | 1,112 m | 10,821 m | 0.40 g |
| PINN-Bi-LSTM (v2) | 584 m | 514 m | 1,031 m | 10,613 m | 0.10 g |
| PINN-Transformer + EKF (v2) | 578 m | 428 m | 1,026 m | 10,404 m | 0.086 g |

**기상 반영** (2026-10 실제 기상 + 분석장 오차 섭동, IP 오차 / CEP 포함률)

| 추정기 | IP 오차 | 포함률 |
|---|---|---|
| EKF, 표준 대기 | 2,633 m | 0.08 |
| EKF, 직전 1년 기후값 | 524 m | 0.47 |
| EKF, 선택 일자 Open-Meteo 프로파일 | 339 m | 0.65 |
| 하이브리드 v2 (표준 대기 학습) | 2,779 m | 0.11 |
| 하이브리드, 직전 1년 기상으로 학습 | 720 m | 0.63 |
| 하이브리드, 직전 1년 기상 학습 + 선택 일자 기상 입력 | 683 m | 0.60 |

- 잡음 증강으로 고잡음 붕괴(v1 12.2 km)가 사라졌고, 물리 잔차는 0.23 g → 0.086 g으로 줄었습니다.
- 물리 손실(PINN 대 data only, 같은 v2 조건)은 잔차를 0.40 → 0.10 g으로 확실히 줄이지만, IP 오차 이득은 ID 10%(−61 m)와 OOD(−3.9 km)에서만 유의하고 ID 15%·고잡음에서는 불확실합니다.
- **인코더를 Bi-LSTM으로 바꿔도**(§9.11) 물리 손실은 잔차를 0.40 → 0.10 g(76%)으로 줄이고, IP 오차 중앙값은 ID 10%·15%·고잡음 모두에서 유의하게 줄었습니다(ID 10% 668 → 584 m). 다만 RMSE는 ID 10%에서 1,047 → 1,035 m로 거의 같아 꼬리 오차는 남고, 관측 5%처럼 학습 범위 밖에서는 두 모델 모두 실패합니다.
- **Bi-LSTM 후속 실험**(§9.11): 잔차 감소는 seed 3개 모두 73–76%로 재현되고, IP 중앙값 이득은 ID 15%에서 3/3, ID 10%에서 2/3 seed만 유의합니다. RTS 입력을 쓰면 ID 10% RMSE가 1,035 → 933 m(1,000 m 기준 충족, EKF의 1.25배), 고잡음 중앙값이 1,031 → 726 m로 줄고, 관측 5–20%로 넓혀 학습하면 ID 5% 붕괴가 6,982 → 1,569 m로 해결됩니다. RTS 입력 모델을 9,000 step으로 두 배 학습하면 ID 10% RMSE가 686 m(EKF의 0.92배)로 평가 기준을 모두 충족하며, 콘솔에서 `LSTM-PINN (RTS)`로 실행할 수 있습니다.
- **확장 시험**(§9.14–9.16): 활공 기동 표적은 기동이 관측 창 이후에 시작돼 EKF·IMM·PINN 모두 탄착 오차 약 35 km(포함률 0)이고, 기동 가설을 섞은 Monte Carlo 영역은 크기를 보정하면 실제 탄착점을 87%(넓이 약 7,400 km²) 포함합니다. 받음각·롤을 넣은 축소 6-DOF 진값은 탄착점을 중앙값 59 m 옮기지만 그 영향이 관측 구간에서 흡수되어 추정 오차는 바뀌지 않습니다. 공개 관측된 Hayabusa 캡슐 재진입에서 이 연구의 항력·대기 모델은 3초 뒤 위치를 53 m(관측 정밀도 100 m) 오차로 예측합니다.
- **다중 레이더 융합**(§9.12): 같은 트랙을 레이더 2대로 보고 EKF에서 융합하면 IP 오차 중앙값이 ID 5% 1,429 → 1,200 m, ID 10% 340 → 310 m, 고잡음 629 → 548 m로 줄어듭니다.
- 대기 모델이 IP 오차의 가장 큰 원인입니다. 선택 일자 기상을 쓰면 EKF 오차가 표준 대기 대비 87% 줄어 기본 설정으로 채택했습니다.
- Savitzky–Golay 특징을 쓰는 신경망은 같은 물리 모델을 쓰는 EKF/UKF보다 부정확하고 OOD에 취약합니다. 확실한 이점은 지연입니다(ONNX Runtime 0.87 ms 대 EKF + MC 228 ms).
- **PINN → EKF 되먹임**: PINN의 탄도계수 예측을 EKF 사전정보로 쓰면 5개 시험 분할 모두에서 EKF보다 정확합니다(ID 5% 1,429 → 956 m, OOD 438 → 363 m). 신경망은 필터를 대체할 때보다 필터 안에서 쓸 때 가장 효과적이었습니다.
- **RTS 평활 특징**: 입력 속도·가속도를 Savitzky–Golay 대신 EKF-RTS 평활로 만들면 PINN 단독 오차가 ID 10% 733 → 437 m, 고잡음 1,704 → 607 m(EKF 629 m보다 정확)로 줄어듭니다.
- **seed 반복**: 물리 손실의 IP 정확도 이득은 seed 2쌍 모두에서 ID 10%·OOD에만 일관됩니다.
- **앙상블(seed 3개)**: ID에서 IP 오차와 CEP 포함률이 개선되지만(ID 10% 578 → 514 m), OOD는 개선되지 않습니다. seed만 바꾼 앙상블은 분포 밖 입력을 알아채지 못합니다.
- **분포 밖 감지(§9.8)**: PINN 내부 표현의 Mahalanobis 거리로 OOD를 가려내고(AUROC 0.999), 기준을 넘는 트랙을 EKF로 넘기면 OOD 오차가 11.7 → 0.44 km로 줄어듭니다. 콘솔도 같은 기준으로 "분포 밖 → EKF" 전환을 합니다.
- **모델 불일치(§9.9)**: 실제 비행에만 Cd(M) 곡선 오차나 약한 양력을 넣으면 필터와 신경망의 격차가 줄지만, 불일치 데이터로 다시 학습한 PINN도 EKF를 넘지 못합니다(양력 1,142 m vs 1,125 m). 다만 CEP 포함률은 0.11 → 0.60으로 훨씬 정직해집니다. 같은 데이터에서 물리 손실은 seed 2쌍 모두 오차를 줄였습니다(Cd −142·−135 m, 양력 −63·−43 m).
- **기동 대응(§9.9)**: 정점 이후까지 추적해도 약한 양력은 혁신 검정·IMM으로 감지되지 않습니다(레이더 창 안의 양력 가속도가 비행 전체 최대의 약 5%). 예측에 기동 가설을 넣으면 CEP 포함률이 0.07 → 0.43으로 오르지만 CEP가 약 2배로 넓어집니다.
- **물리 손실 가중치(§9.7, REQ-F-03)**: λ를 1 → 10으로 키워 이어 학습하면 잔차가 0.084 → 0.066 g으로 줄지만 IP 오차가 같은 학습량 대조보다 52% 커집니다. 목표 0.05 g에는 못 미칩니다.
- **교전 판단 시점(§9.6, REQ-P-03)**: PINN β 사전을 쓰면 보정 CEP ≤ 300 m 기준 판단이 중앙값 3.5 s, 평균 9.8 s 빨라집니다(목표 +25 s 미달).
- **콘솔 비행 재생**: 발사체 유형(단·중·장거리 탄도 미사일급, 관측 로켓, 상단 낙하 잔해의 일반 예시)을 고르고 장소·날씨를 정하면, 시나리오 화면에서 발사체가 실제 대기 속을 움직이며 대류권계면·제트기류·희박 대기·음속 구간·최대 동압·레이더 관측 종료 같은 환경 변화 시점을 보여 줍니다. 화면 테마는 라이트·다크·밀리터리 중 고를 수 있고, 모든 테마의 글자 대비를 CI에서 검사합니다.
- 콘솔은 표준 대기 시나리오의 PINN 추정에 RTS 입력 모델(`pinn_tf_v2_rts`, 서버에서 EKF-RTS 평활 후 ONNX 추론)을 씁니다.
- 기상 시나리오에는 `wx_hybrid_date`를 씁니다. 자세한 표와 해석은 프로젝트 페이지 §9에 있습니다.

## 작성

인공지능 프론티어 · 이정원 (23012146)

학술 목적의 개념 연구이며 모든 데이터는 공개 물리 모델로 생성한 합성 데이터입니다.
