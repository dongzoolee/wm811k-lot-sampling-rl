# 로트 단위 적응형 웨이퍼 검사 샘플링 (WM-811K × 강화학습)

CSEG516 강화학습 텀프로젝트 · 20201612 이동주

반도체 팹은 웨이퍼 25장을 한 로트로 묶어 같은 장비에 함께 흘려보낸다. 검사 장비는 비싸고 느려서 로트마다 몇 장만 골라 검사한다. 이 프로젝트는 실제 팹 웨이퍼맵 데이터셋 WM-811K로 **"한 장 더 검사할지(INSPECT), 남은 웨이퍼를 통과시킬지(RELEASE), 로트를 전수 검사로 보낼지(HOLD)"**를 고르는 강화학습 환경을 만들고, 고정 샘플링·SPRT·모델 기반 DP·표 형식 RL·신경망 RL을 비교한다.

- 보고서(PPT): [`report/lot_sampling_rl_report.pptx`](report/lot_sampling_rl_report.pptx) · PDF: [`report/lot_sampling_rl_report.pdf`](report/lot_sampling_rl_report.pdf)
- 학습된 신경망 가중치: [`results/models/`](results/models/) (아래 [모델 내려받기](#학습된-모델-내려받기))

## 핵심 결과

라벨 기준(전부 라벨된 25장 로트 4,415개), test 로트당 평균 비용(검사 1장 = 1, 놓친 불량 1장 = 비용 비율), seed 5개 평균 ± 95% 신뢰구간. 굵은 글씨가 비율별 최저(비율 50은 전수 검사 25.00과 동률인 방법이 여럿). 전체 표: [`results/figures/table_main.md`](results/figures/table_main.md), die 불량률 기준: [`table_failrate.md`](results/figures/table_failrate.md).

| 방법 | 비율 2 | 비율 5 | 비율 10 | 비율 20 | 비율 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1·13·25번 + 보류 | 9.21 ± 0.23 | 11.49 ± 0.18 | 15.28 ± 0.57 | 22.87 ± 1.45 | 45.63 ± 4.12 |
| 규칙 (m장, r개) 튜닝 | 5.64 ± 0.33 | 9.17 ± 0.23 | 14.56 ± 0.61 | 22.40 ± 0.72 | 25.04 ± 0.12 |
| SPRT 튜닝 | 5.07 ± 0.07 | 8.67 ± 0.25 | 14.56 ± 0.58 | 22.51 ± 0.63 | 25.34 ± 0.16 |
| DP (베타-이항) | 5.37 ± 0.60 | 10.29 ± 0.22 | 16.01 ± 0.46 | 22.25 ± 0.68 | 27.60 ± 0.80 |
| DP (경험적 사전) | 5.02 ± 0.07 | 8.64 ± 0.25 | 14.43 ± 0.61 | 22.19 ± 0.79 | **25.00 ± 0.00** |
| DP (제품 위험군 4) | 4.32 ± 0.08 | **8.17 ± 0.33** | **13.71 ± 0.55** | **20.20 ± 0.60** | 25.10 ± 0.62 |
| Q-learning | 5.26 ± 0.44 | 10.04 ± 1.81 | 15.84 ± 1.49 | 23.56 ± 1.32 | 25.32 ± 0.32 |
| MC control (α 0.01, 50만) | 5.07 ± 0.07 | 8.68 ± 0.23 | 14.69 ± 0.75 | 25.00 ± 0.00 | 25.00 ± 0.00 |
| Double Q (α 0.01, 50만) | 5.10 ± 0.07 | 8.90 ± 0.34 | 14.61 ± 0.69 | 25.00 ± 0.00 | 25.04 ± 0.07 |
| DQN (확장 state) | **4.29 ± 0.16** | 8.21 ± 0.55 | 14.08 ± 1.19 | 21.05 ± 1.36 | 27.06 ± 3.50 |
| REINFORCE (확장 state) | 5.40 ± 0.87 | 8.40 ± 0.48 | 13.74 ± 0.92 | 20.56 ± 0.45 | 25.00 ± 0.00 |
| A2C (확장 state) | 5.64 ± 0.33 | 8.45 ± 0.50 | 13.86 ± 0.49 | 20.74 ± 0.95 | 25.00 ± 0.00 |

![검사율 대 escape rate](results/figures/fig_pareto_main.png)

1. **적응형이 고정 샘플링을 이긴다.** 1·13·25번 고정 샘플링 + 불량이면 보류는 (t, d) 최적 DP보다 비율 5에서 33.0%, 비율 10에서 5.9% 비싸다. 비율 50에서는 불량 1~2장짜리 로트를 샘플링으로 못 잡아 전수 검사가 최적이다.
2. **모델이 틀리면 DP도 진다.** 로트 불량 장수의 경험적 분포를 쓴 DP가 (t, d) 정책 중 최적이다. 베타-이항 DP는 0장·25장에 몰린 U자 분포를 못 맞춰 비율 5에서 19.1% 비싸고, 독립 이항 DP는 '전부 통과' 아니면 '전수 검사'로 퇴화한다.
3. **튜닝한 고전 방법은 강하다.** 비율마다 val로 튜닝한 규칙(m장, r개)과 SPRT는 경험적 DP와 0.4~1.5% 차이다.
4. **표 형식 RL은 분산 큰 보상에 약하다.** α 0.05·15만 에피소드에서는 DP보다 오래 검사하고(비율 10: Q-learning +9.7%), 비율 20에서 MC·SARSA·Double Q가 전수 검사로 무너진다. α 0.01·50만 에피소드면 비율 2~10에서 MC +0.5~1.8%, Double Q +1.2~3.1%까지 다가가지만 비율 20의 붕괴는 남는다. 시작 상태 가치를 비율 20·50에서 Q-learning만 실제보다 낮은 비용으로 추정한다(-5.7%, -2.7%, 최대화 편향). Double Q-learning은 0 근처다.
5. **신경망 RL은 (t, d) DP보다 싸지만, 이득은 제품 정보에서 온다.** 확장 state의 DQN은 비율 2에서 -14.5%, REINFORCE는 비율 20에서 -7.3%다. state 구성 실험에서 제품 정보만 더해도 이득의 대부분이 나오고, 패턴·die 불량률만으로는 기준 DP와 같다. 제품 위험군 4개로 나눈 DP와는 유의한 차이가 없다.
6. **die 불량률 기준에서는 RL이 제품 위험군 DP도 이긴다.** REINFORCE가 비율 10·20·50에서 제품 위험군 DP보다 3.9 ± 1.2%, 10.0 ± 1.4%, 15.4 ± 2.5% 싸다(같은 seed 짝 비교). 검사한 웨이퍼의 연속 불량률이 로트 위험을 알려 주는데, 손으로 만든 모델은 이를 못 쓴다.
7. **웨이퍼 순서와 직전 결과는 쓸모없다.** waferIndex 순서·직전 결과를 state에 넣어도 이득이 없다(로트 안 웨이퍼의 교환 가능성과 일치). 할인율 γ < 1은 해롭다(Q-learning γ 0.8: 22.98 vs γ 1: 15.84).

![DP 대비 비용](results/figures/fig_relative_main_compact.png)


## 반도체 용어 (비유)

| 용어 | 뜻 | 비유 |
| --- | --- | --- |
| 웨이퍼 | 칩 수백~수천 개를 한꺼번에 만드는 지름 30cm 실리콘 판 | 쿠키 수백 개를 한 번에 굽는 오븐 판 |
| die | 웨이퍼 위 칩 하나 | 판 위의 쿠키 하나 |
| 로트(lot) | 웨이퍼 25장 묶음. 한 상자(FOUP)에 담겨 같은 장비를 비슷한 시간대에 거친다 | 같은 오븐에서 연달아 구운 25판 |
| 검사 샘플링 | 비싼 검사 장비로 로트에서 몇 장만 골라 검사 | 25판 중 몇 판만 맛보기 |
| 웨이퍼맵 | die별 정상/불량을 웨이퍼 모양대로 그린 그림 | 판 위에서 탄 쿠키 위치 지도 |

오븐 온도가 틀어지면 그 오븐에서 나온 판이 한꺼번에 탄다. 마찬가지로 장비 문제가 생기면 같은 로트 웨이퍼가 함께 망가지는 경향이 있어서, 몇 장만 봐도 로트 전체를 짐작할 수 있다. 적응형 샘플링이 고정 샘플링보다 나을 수 있는 것도 이 때문이다.

> **중요한 가정.** WM-811K 웨이퍼맵은 공정 중간 검사 결과가 아니라 공정이 끝난 뒤 칩마다 전기 테스트를 한 결과이고, 이 테스트는 보통 모든 웨이퍼에 한다. 이 프로젝트는 **웨이퍼맵을 공정 중간 검사 결과의 대용(proxy)으로 가정**한다. 실제 중간 검사(결함 검사·계측)와는 결함 종류와 비용 구조가 다를 수 있다.

## 데이터와 로트 구조 (1단계 분석)

WM-811K(`LSWMD.pkl`)는 웨이퍼맵 811,457장, 로트 46,293개다. die마다 0(없음)/1(정상)/2(불량)이고, 약 17.3만 장에 8개 패턴(Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch) 또는 none 라벨이 있다. 분석 스크립트: `scripts/explore_lots.py` → [`results/eda/`](results/eda/).

| 확인한 것 | 결과 |
| --- | --- |
| 로트당 웨이퍼 수 | 25장 로트는 47%, 중앙값 24장 ([그림](results/eda/fig_lot_size.png)) |
| 라벨이 로트 단위인지 | 전부 라벨 4,685로트 / 일부 6,077 / 없음 35,531. 일부 라벨 로트는 라벨 웨이퍼에 패턴이 더 많아(20% vs 12%) 선택 편향 → 주 실험은 **전부 라벨된 25장 로트 4,415개**만 사용 ([그림](results/eda/fig_label_coverage.png)) |
| 같은 로트 안 불량 상관 | P(불량) 10.9% → P(불량 \| 같은 로트 다른 웨이퍼 불량) **58.2%** (5.35배). 불량 0장 로트 36.5%(독립 가정 예측 5.6%), 분산이 이항분포의 13.7배, ICC 0.41 ([그림](results/eda/fig_defects_per_lot.png)) |
| 패턴별 위험 | Edge-Ring이 보이면 같은 로트 나머지의 93.4%가 불량, Scratch는 6.2% ([그림](results/eda/fig_conditional.png)) |
| 웨이퍼 순서 효과 | 없음. waferIndex로 k칸 떨어진 웨이퍼의 조건부 불량률이 k와 무관 → 로트 안 웨이퍼는 교환 가능, (t, d)가 충분 통계량 ([그림](results/eda/fig_order_offset.png)) |
| 웨이퍼맵 크기 | 서로 다른 맵 크기 632종, die 수 중앙값 953 (3 ~ 48,099) ([그림](results/eda/fig_map_size.png)) |

전체 수치는 [`results/eda/summary.md`](results/eda/summary.md)에 있다.

## 문제 정의 (MDP)

| 요소 | 정의 |
| --- | --- |
| 에피소드 | 25장 로트 1개. 웨이퍼 순서는 로트마다 무작위로 섞는다 |
| 행동 | `INSPECT` 다음 웨이퍼 검사 · `RELEASE` 남은 웨이퍼 통과 · `HOLD` 남은 웨이퍼 전수 검사 |
| 보상 | INSPECT `-c_insp` · RELEASE `-c_escape × 놓친 불량 장수` · HOLD `-c_insp × 남은 장수`. `c_insp = 1`, 비율 `c_escape / c_insp ∈ {2, 5, 10, 20, 50}` |
| 표 형식 state | (검사한 장 수 t, 찾은 불량 수 d), 351개 |
| 확장 state (23차원) | t/25, d/25, d/t, t=0 여부, 직전 결과 one-hot · 찾은 패턴 종류 8비트 · 검사한 웨이퍼의 평균·최대 die 불량률과 동심원 4구간 불량률 · 제품(die 수) 사전 불량률과 log(die 수) |
| 불량 웨이퍼 | 주 실험: `failureType`이 none이 아닌 웨이퍼. 보조 실험: die 불량률 > 0.2 (라벨 없는 로트 포함 21,762로트) |

로트 단위로 train/val/test = 60/20/20으로 나누고, seed마다 분할 자체를 바꾼다(seed 0~4). 제품 사전 불량률은 train 로트로만 계산한다.

## 방법

| 분류 | 방법 |
| --- | --- |
| 고정 규칙 | 검사 안 함, 전수 검사, 고정 3장(반응 없음), 무작위 k장(k=1,3,5) + 불량이면 보류, 1·13·25번 + 보류 |
| 튜닝 규칙 | 처음 m장 검사 후 불량 r개 이상이면 HOLD (m, r을 val로 튜닝) · SPRT (θ0, θ1은 train 로트의 2성분 이항 혼합, α·β·최대 검사 수를 val로 튜닝) |
| 모델 기반 DP | 로트 불량 장수 K의 사전분포(이항 / 베타-이항 / 경험적 / 제품 위험군 4개별 경험적) → 초기하 사후분포로 전이 확률 → **Value Iteration** (lec2) |
| 표 형식 RL | MC control (lec3), SARSA · Q-learning (lec4), Double Q-learning. α 0.05·15만 에피소드와 α 0.01·50만 에피소드 두 설정 |
| 신경망 RL | DQN (Double DQN, lec6), REINFORCE with baseline (lec7), A2C (lec8) |

모든 알고리즘은 `lotrl/`에 직접 구현했다(강의 예제 코드 스타일을 따르되 인터넷 코드를 가져오지 않음).

## 실행 방법

```bash
cd CSEG516-RL/term-project
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 데이터 준비

1. Kaggle [WM-811K wafer map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)에서 `archive.zip`(157MB, 안에 `LSWMD.pkl` 2.1GB, CC0)을 받는다. Kaggle 로그인이 필요하다.
2. 저장소 밖에 푼다: `mkdir -p ~/datasets/wm811k && unzip archive.zip -d ~/datasets/wm811k`
3. 다른 경로를 쓰면 `WM811K_PKL=/path/LSWMD.pkl`, `WM811K_CACHE=/path/cache`를 지정한다.

처음 실행할 때 `wm811k` 모듈이 pickle을 읽어 `~/datasets/wm811k/cache/`에 압축 캐시(1.9GB, memmap)를 만든다(약 2분).

### 재현 명령

```bash
.venv/bin/python -m scripts.explore_lots
.venv/bin/python -m scripts.run_experiments main order hparams features failrate --workers 7
.venv/bin/python -m scripts.make_figures
.venv/bin/python -m report.make_slides
.venv/bin/python -m pytest -q
```

`run_experiments`는 작업마다 `results/<실험>/runs/<작업>.json`을 쓰고 이미 있는 작업은 건너뛴다(`--rerun`으로 다시 실행). Apple M3 CPU 7프로세스로 1,430개 작업이 약 1시간 40분 걸린다. 특정 방법만 돌리려면 `--only qlearning dqn`처럼 쓴다. PPT의 PDF 내보내기에는 LibreOffice(`soffice`)와 Pretendard 폰트가 필요하다.

## 학습된 모델 내려받기

신경망 정책 가중치는 [`results/models/`](results/models/)에 PyTorch `state_dict`로 있다(파일당 약 80KB). 파일 이름은 `<방법>__<변형>__r<비용 비율>__s<seed>.pt`다.

```python
from lotrl.deep import load_policy
from lotrl.evaluate import evaluate
from lotrl.data import SETTINGS, load_split_lots

policy = load_policy("results/models/main/dqn__default__r10__s0.pt")
split = load_split_lots(SETTINGS["label"])
print(evaluate(policy, split.test, cost_ratio=10.0).as_dict())
```

표 형식 정책(DP, Q-learning 등)은 각 실행 JSON의 `table` 필드(26×26, 행 t·열 d, 0=INSPECT 1=RELEASE 2=HOLD)에 들어 있다.

## 저장소 구조

```
wm811k/          WM-811K 로더(옛 pandas pickle 호환), 압축 캐시, 로트 단위 분할 (다른 프로젝트에서도 재사용)
lotrl/           환경(LotInspectionEnv, 벡터화 LotBatch), 정책, 로트 불량 모델, DP, 표 형식·신경망 에이전트, 평가
scripts/         explore_lots.py (1단계 분석), run_experiments.py (실험), make_figures.py (표·그림)
report/          PPT 생성 스크립트와 보고서
results/         eda/ (데이터 분석), <실험>/runs/*.json (실행별 결과), figures/ (표·그림), models/ (신경망 가중치)
tests/           회귀 테스트 (환경 참조 구현 대조, DP 값 검증, 분할 무결성, 에이전트 수렴)
```

## 관련 연구

- A. Dekhovich, O. Soloviev, M. Verhaegen, "Sequential wafer map inspection via feedback loop with reinforcement learning," *Expert Systems with Applications* 275:126996, 2025.
- A. Dekhovich, O. Soloviev, "SupConWI-RL," ICCV Workshops, 2025.
- A. Dekhovich, Smith, O. Soloviev, "UFLD," arXiv:2610.40421, 2026. (MixedWM38에서 웨이퍼 한 장 안의 패치 169개 중 다음 패치를 PPO로 고르고 conformal prediction으로 멈춤)
- US Patent 11,740,560, "Method for determining an inspection strategy for a group of substrates in a semiconductor manufacturing process."
- "A Reinforcement Learning Framework for Good die in bad neighborhood," DATE.
- M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets," *IEEE Trans. Semiconductor Manufacturing* 28(1), 2015. (WM-811K)
- Kaggle 노트북 [loozin/wm-811k-wafermap](https://www.kaggle.com/code/loozin/wm-811k-wafermap): 패턴 웨이퍼 25,519장을 59차원 손 특징(영역 밀도·Radon 변환·기하)과 One-vs-One LinearSVC로 분류한다(test 정확도 79%). 웨이퍼 단위 분류이고 `lotName`·`waferIndex`는 쓰지 않는다.
- A. Wald, "Sequential Tests of Statistical Hypotheses," *Annals of Mathematical Statistics* 16(2), 1945. (SPRT)

위 Dekhovich 등의 연구는 **웨이퍼 한 장 안에서** 어디를 측정할지 고른다. 이 프로젝트는 **로트(25장) 단위로** 몇 장을 검사하고 언제 로트를 통과·보류할지 고르는 다른 문제다.
