# 강화학습으로 상자(로트) 단위 웨이퍼 검사 줄이기 (WM-811K)

CSEG516 강화학습 텀프로젝트 · 20201612 이동주

반도체 공장은 웨이퍼 25장을 한 상자(로트)에 담아 같은 장비에서 함께 처리한다. 검사 장비는 비싸고 느려서 상자마다 몇 장만 골라 검사한다. 이 프로젝트는 실제 공장의 웨이퍼맵 데이터셋 WM-811K로 "**한 장 더 검사할지(INSPECT), 남은 웨이퍼를 통과시킬지(RELEASE), 상자를 전수 검사로 보낼지(HOLD)**"를 고르는 강화학습 환경을 만들고, 고정 샘플링·SPRT·모델 기반 DP·Tabular RL·Deep RL을 비교한다.

- 보고서(발표 슬라이드 PDF): [`report/report_20201612.pdf`](report/report_20201612.pdf)
- 학습된 신경망 가중치: [`results/models/`](results/models/) (아래 [모델 내려받기](#학습된-모델-내려받기))

## 핵심 결과

라벨 기준(전부 라벨된 25장 상자 4,415개), test 상자당 평균 비용(검사 1장 = 1, 통과된 불량 1장 = 비용 비율), seed 5개 평균 ± 95% 신뢰구간. 굵은 글씨가 비율별 최저(비율 50은 전수 검사 25.00과 동률인 방법이 여럿). 전체 표: [`results/figures/table_main.md`](results/figures/table_main.md), 불량 칩 비율 기준: [`table_failrate.md`](results/figures/table_failrate.md).

| 방법 | 비율 2 | 비율 5 | 비율 10 | 비율 20 | 비율 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1·13·25번 고정 + HOLD | 9.21 ± 0.23 | 11.49 ± 0.18 | 15.28 ± 0.57 | 22.87 ± 1.45 | 45.63 ± 4.12 |
| 규칙 (m장, r개) 튜닝 | 5.64 ± 0.33 | 9.17 ± 0.23 | 14.56 ± 0.61 | 22.40 ± 0.72 | 25.04 ± 0.12 |
| SPRT 튜닝 | 5.07 ± 0.07 | 8.67 ± 0.25 | 14.56 ± 0.58 | 22.51 ± 0.63 | 25.34 ± 0.16 |
| DP (베타-이항) | 5.37 ± 0.60 | 10.29 ± 0.22 | 16.01 ± 0.46 | 22.25 ± 0.68 | 27.60 ± 0.80 |
| DP(경험적) | 5.02 ± 0.07 | 8.64 ± 0.25 | 14.43 ± 0.61 | 22.19 ± 0.79 | **25.00 ± 0.00** |
| DP (제품 위험군 4) | 4.32 ± 0.08 | **8.17 ± 0.33** | **13.71 ± 0.55** | **20.20 ± 0.60** | 25.10 ± 0.62 |
| Q-learning (α 0.05, 15만) | 5.26 ± 0.44 | 10.04 ± 1.81 | 15.84 ± 1.49 | 23.56 ± 1.32 | 25.32 ± 0.32 |
| MC control (α 0.01, 50만) | 5.07 ± 0.07 | 8.68 ± 0.23 | 14.69 ± 0.75 | 25.00 ± 0.00 | 25.00 ± 0.00 |
| Double Q (α 0.01, 50만) | 5.10 ± 0.07 | 8.90 ± 0.34 | 14.61 ± 0.69 | 25.00 ± 0.00 | 25.04 ± 0.07 |
| DQN (확장 state) | **4.29 ± 0.16** | 8.21 ± 0.55 | 14.08 ± 1.19 | 21.05 ± 1.36 | 27.06 ± 3.50 |
| REINFORCE (확장 state) | 5.40 ± 0.87 | 8.40 ± 0.48 | 13.74 ± 0.92 | 20.56 ± 0.45 | 25.00 ± 0.00 |
| A2C (확장 state) | 5.64 ± 0.33 | 8.45 ± 0.50 | 13.86 ± 0.49 | 20.74 ± 0.95 | 25.00 ± 0.00 |

![검사율 대 escape rate](results/figures/fig_pareto_main.png)

1. **적응형 정책이 고정 샘플링보다 비용이 낮다.** 1·13·25번 고정 + HOLD(불량이면 전수 검사)는 (t, d)만 보는 최적 정책인 DP(경험적)보다 비용이 비율 5에서 33.0%, 비율 10에서 5.9% 높다. 비율 50에서는 불량이 1~2장뿐인 상자를 몇 장만 검사해서는 찾기 어려워 25장 모두 검사가 최선이다.
2. **불량 분포를 잘못 가정한 DP는 비용이 높다.** 상자당 불량 장수의 실제 분포를 쓴 DP(경험적)가 (t, d) 정책 중 최적이다. 베타-이항 DP는 불량 0장·25장 상자가 많은 U자 분포를 맞추지 못해 비율 5에서 비용이 19.1% 높다. 독립 이항 DP는 모든 상자를 '전부 통과'시키거나 '전수 검사'하는 정책만 고른다.
3. **비율마다 튜닝한 SPRT는 DP(경험적)와 비용이 거의 같다.** val 상자로 튜닝한 SPRT는 DP(경험적)와 비용 차이가 0.3~1.4%다. 규칙(m장, r개)은 비율 2에서 12%, 비율 5에서 6% 더 높다.
4. **Tabular RL은 escape 보상의 분산이 커서 필요 이상으로 검사한다.** α 0.05·15만 에피소드에서는 DP보다 오래 검사하고(비율 10: Q-learning +9.7%), 비율 20에서 MC·SARSA·Double Q는 모든 상자를 25장 다 검사한다. α 0.01·50만 에피소드로 학습하면 비율 2~10에서 DP(경험적)와 차이가 MC +0.5~1.8%, Double Q +1.2~3.0%로 줄지만, 비율 20에서 25장 다 검사하는 문제는 그대로다. 비율 20·50에서 Q-learning은 시작 state의 비용을 실제보다 5.7%, 2.7% 낮게 추정한다(최대화 편향). Double Q-learning은 차이가 0에 가깝다.
5. **Deep RL은 DP(경험적)보다 비용이 낮지만, 이 차이는 대부분 제품 정보에서 온다.** 확장 state의 DQN은 비율 2에서 −14.5%, REINFORCE는 비율 20에서 −7.3%다. state 구성 실험에서 제품의 과거 불량률만 더해도 비용이 대부분 줄고, 패턴·불량 칩 비율만 더하면 DP(경험적)와 비용이 같다. 제품을 위험군 4개로 나눠 쓰는 DP(제품 위험군 DP)와는 비용 차이가 2% 안쪽이다.
6. **불량 칩 비율 기준에서는 REINFORCE의 비용이 제품 위험군 DP보다도 낮다.** 비율 10·20·50에서 제품 위험군 DP보다 비용이 3.9 ± 1.2%, 10.0 ± 1.4%, 15.4 ± 2.5% 낮다(같은 seed끼리 비교). 검사한 웨이퍼의 불량 칩 비율은 상자가 얼마나 나쁜지 바로 보여 주지만, 연속값이라 DP 모델에는 넣기 어렵다. Deep RL은 이 값을 state로 바로 받는다.
7. **웨이퍼 순서와 직전 결과는 불량 여부와 관련이 없다.** 원래 번호(waferIndex) 순서로 돌리거나 직전 결과를 state에 넣어도 비용이 줄지 않는다. 상자 안 웨이퍼는 위치와 상관없이 불량 확률이 같기 때문이다. 할인율 γ < 1이면 앞으로 낼 검사 비용을 깎아 보아 검사를 너무 많이 한다(Q-learning γ 0.8: 22.98, γ 1: 15.84).

![DP 대비 비용](results/figures/fig_relative_main_compact.png)

## 반도체 용어 (비유)

| 용어 | 뜻 | 비유 |
| --- | --- | --- |
| 웨이퍼 | 칩 수백~수천 개를 한꺼번에 만드는 지름 30cm 실리콘 판 | 쿠키 수백 개를 한 번에 굽는 오븐 판 |
| die | 웨이퍼 위 칩 하나 | 판 위의 쿠키 하나 |
| 상자(로트, lot) | 웨이퍼 25장 묶음. 한 상자(FOUP)에 담겨 같은 장비를 비슷한 시간대에 거친다 | 같은 오븐에서 연달아 구운 25판 |
| 검사 샘플링 | 비싼 검사 장비로 상자에서 몇 장만 골라 검사 | 25판 중 몇 판만 맛보기 |
| 웨이퍼맵 | die별 정상/불량을 웨이퍼 모양대로 그린 그림 | 판 위에서 탄 쿠키 위치 지도 |

오븐 온도가 틀어지면 그 오븐에서 나온 판이 한꺼번에 탄다. 마찬가지로 장비에 문제가 생기면 같은 상자의 웨이퍼가 함께 망가지기 쉬워서, 앞 몇 장의 검사 결과로 나머지 웨이퍼의 불량 여부를 예측할 수 있다. 결과를 보고 검사를 더 할지 정하는 적응형 정책이 고정 샘플링보다 비용이 낮은 것도 이 때문이다.

> **중요한 가정.** WM-811K 웨이퍼맵은 공정 중간 검사 결과가 아니라 공정이 끝난 뒤 칩마다 전기 테스트를 한 결과이고, 이 테스트는 보통 모든 웨이퍼에 한다. 이 프로젝트는 **이 웨이퍼맵을 공정 중간 검사에서 봤을 결과로 가정**하고 쓴다. 실제 중간 검사(결함 검사·계측)와는 결함 종류와 비용 구조가 다를 수 있다.

## 데이터와 상자 구조 (1단계 분석)

WM-811K(`LSWMD.pkl`)는 웨이퍼맵 811,457장, 상자 46,293개다. die마다 0(없음)/1(정상)/2(불량)이고, 약 17.3만 장에 8개 패턴(Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch) 또는 none 라벨이 있다. 분석 스크립트: `scripts/explore_lots.py` → [`results/eda/`](results/eda/).

| 확인한 것 | 결과 |
| --- | --- |
| 상자당 웨이퍼 수 | 25장 상자는 47%, 중앙값 24장 ([그림](results/eda/fig_lot_size.png)) |
| 라벨이 상자 단위인지 | 전부 라벨된 상자 4,685개 / 일부만 6,077개 / 없음 35,531개. 일부만 라벨된 상자는 라벨이 불량 웨이퍼에 더 많이 붙어 있어(20% vs 12%) 섞으면 불량률이 부풀어 보인다. 그래서 주 실험은 **전부 라벨된 25장 상자 4,415개**만 사용 ([그림](results/eda/fig_label_coverage.png)) |
| 같은 상자 안 불량 상관 | P(불량) 10.9% → P(불량 \| 같은 상자 다른 웨이퍼 불량) **58.2%** (5.35배). 불량 0장 상자 36.5%(독립 가정 예측 5.6%), 분산이 이항분포의 13.7배, ICC 0.41 ([그림](results/eda/fig_defects_per_lot.png)) |
| 패턴별 위험 | Edge-Ring이 보이면 같은 상자 나머지의 93.4%가 불량, Scratch는 6.2% ([그림](results/eda/fig_conditional.png)) |
| 웨이퍼 순서 효과 | 없음. waferIndex로 k칸 떨어진 웨이퍼의 조건부 불량률이 k와 무관 → 상자 안 웨이퍼는 교환 가능, (t, d)가 충분 통계량 ([그림](results/eda/fig_order_offset.png)) |
| 웨이퍼맵 크기 | 서로 다른 맵 크기 632종, die 수 중앙값 953 (3 ~ 48,099) ([그림](results/eda/fig_map_size.png)) |

전체 수치는 [`results/eda/summary.md`](results/eda/summary.md)에 있다.

## 문제 정의 (MDP)

| 요소 | 정의 |
| --- | --- |
| 에피소드 | 25장 상자 1개. 웨이퍼 순서는 상자마다 무작위로 섞는다 |
| 행동 | `INSPECT` 다음 웨이퍼 검사 · `RELEASE` 남은 웨이퍼 통과 · `HOLD` 남은 웨이퍼 전수 검사 |
| 보상 | INSPECT `-c_insp` · RELEASE `-c_escape × 통과된 불량 장수` · HOLD `-c_insp × 남은 장수`. `c_insp = 1`, 비율 `c_escape / c_insp ∈ {2, 5, 10, 20, 50}` |
| Tabular state | (검사한 장 수 t, 찾은 불량 수 d), 351개 |
| 확장 state (23차원) | t/25, d/25, d/t, t=0 여부, 직전 결과 one-hot · 찾은 패턴 종류 8비트 · 검사한 웨이퍼의 평균·최대 불량 칩 비율과 동심원 4구간 불량률 · 제품(die 수) 사전 불량률과 log(die 수) |
| 불량 웨이퍼 | 주 실험: `failureType`이 none이 아닌 웨이퍼. 보조 실험: 불량 칩 비율 > 0.2 (라벨 없는 상자 포함 상자 21,762개) |

상자 단위로 train/val/test = 60/20/20으로 나누고, seed마다 분할 자체를 바꾼다(seed 0~4). 제품 사전 불량률은 train 상자로만 계산한다.

## 방법

| 분류 | 방법 |
| --- | --- |
| 고정 규칙 | 검사 안 함, 전수 검사, 고정 3장(결과와 무관), 무작위 k장(k=1,3,5) + 불량이면 HOLD, 1·13·25번 + HOLD |
| 튜닝 규칙 | 처음 m장 검사 후 불량 r개 이상이면 HOLD (m, r을 val로 튜닝) · SPRT (θ0, θ1은 train 상자의 2성분 이항 혼합, α·β·최대 검사 수를 val로 튜닝) |
| 모델 기반 DP | 상자당 불량 장수 K의 사전분포(이항 / 베타-이항 / 경험적 / 제품 위험군 4개별 경험적) → 초기하 사후분포로 전이 확률 → **Value Iteration** (lec2) |
| Tabular RL | MC control (lec3), SARSA · Q-learning (lec4), Double Q-learning. α 0.05·15만 에피소드와 α 0.01·50만 에피소드 두 설정 |
| Deep RL | DQN (Double DQN, lec6), REINFORCE with baseline (lec7), A2C (lec8) |

모든 알고리즘은 `lotrl/`에 직접 구현했다. 강의 예제 코드의 구조를 따랐고, 외부 코드는 가져오지 않았다.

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
.venv/bin/python -m pytest -q
```

`run_experiments`는 작업마다 `results/<실험>/runs/<작업>.json`을 쓰고 이미 있는 작업은 건너뛴다(`--rerun`으로 다시 실행). Apple M3 CPU 7프로세스로 1,430개 작업이 약 1시간 40분 걸린다. 특정 방법만 돌리려면 `--only qlearning dqn`처럼 쓴다.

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

Tabular 정책(DP, Q-learning 등)은 각 실행 JSON의 `table` 필드(26×26, 행 t·열 d, 0=INSPECT 1=RELEASE 2=HOLD)에 들어 있다.

## 저장소 구조

```
wm811k/          WM-811K 로더(옛 pandas pickle 호환), 압축 캐시, 상자 단위 분할 (다른 프로젝트에서도 재사용)
lotrl/           환경(LotInspectionEnv, 벡터화 LotBatch), 정책, 상자당 불량 장수 모델, DP, Tabular·Deep RL 에이전트, 평가
scripts/         explore_lots.py (1단계 분석), run_experiments.py (실험), make_figures.py (표·그림)
results/         eda/ (데이터 분석), <실험>/runs/*.json (실행별 결과), figures/ (표·그림), models/ (신경망 가중치)
tests/           회귀 테스트 (환경 참조 구현 대조, DP 값 검증, 분할 무결성, 에이전트 수렴)
```

## 관련 연구

- A. Dekhovich, O. Soloviev, M. Verhaegen, "Sequential wafer map inspection via feedback loop with reinforcement learning," *Expert Systems with Applications* 275:126996, 2025.
- A. Dekhovich, O. Soloviev, "SupConWI-RL," ICCV Workshops, 2025.
- US Patent 11,740,560, "Method for determining an inspection strategy for a group of substrates in a semiconductor manufacturing process."
- "A Reinforcement Learning Framework for Good die in bad neighborhood," DATE.
- M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets," *IEEE Trans. Semiconductor Manufacturing* 28(1), 2015. (WM-811K)
- Kaggle 노트북 [loozin/wm-811k-wafermap](https://www.kaggle.com/code/loozin/wm-811k-wafermap): 패턴 웨이퍼 25,519장을 59차원 손 특징(영역 밀도·Radon 변환·기하)과 One-vs-One LinearSVC로 분류한다(test 정확도 79%). 웨이퍼 단위 분류이고 `lotName`·`waferIndex`는 쓰지 않는다.
- A. Wald, "Sequential Tests of Statistical Hypotheses," *Annals of Mathematical Statistics* 16(2), 1945. (SPRT)

위 Dekhovich 등의 연구는 **웨이퍼 한 장 안에서** 어디를 측정할지 고른다. 이 프로젝트는 **상자(25장) 단위로** 몇 장을 검사하고 언제 상자를 RELEASE·HOLD할지 고르는 다른 문제다.
