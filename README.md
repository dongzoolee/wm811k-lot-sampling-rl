# 로트 단위 적응형 웨이퍼 검사 샘플링 (WM-811K × 강화학습)

CSEG516 강화학습 텀프로젝트 · 20201612 이동주

반도체 팹은 웨이퍼 25장을 한 로트로 묶어 같은 장비에 함께 흘려보낸다. 검사 장비는 비싸고 느려서 로트마다 몇 장만 골라 검사한다. 이 프로젝트는 실제 팹 웨이퍼맵 데이터셋 WM-811K로 **"한 장 더 검사할지(INSPECT), 남은 웨이퍼를 통과시킬지(RELEASE), 로트를 전수 검사로 보낼지(HOLD)"**를 고르는 강화학습 환경을 만들고, 고정 샘플링·SPRT·모델 기반 DP·표 형식 RL·신경망 RL을 비교한다.

- 보고서(PPT): [`report/lot_sampling_rl_report.pptx`](report/lot_sampling_rl_report.pptx) · PDF: [`report/lot_sampling_rl_report.pdf`](report/lot_sampling_rl_report.pdf)
- 학습된 신경망 가중치: [`results/models/`](results/models/) (아래 [모델 내려받기](#학습된-모델-내려받기))

<!-- RESULTS -->

## 반도체 용어 (비유)

| 용어 | 뜻 | 비유 |
| --- | --- | --- |
| 웨이퍼 | 칩 수백~수천 개를 한꺼번에 만드는 지름 30cm 실리콘 판 | 쿠키 수백 개를 한 번에 굽는 오븐 판 |
| die | 웨이퍼 위 칩 하나 | 판 위의 쿠키 하나 |
| 로트(lot) | 웨이퍼 25장 묶음. 한 상자(FOUP)에 담겨 같은 장비를 비슷한 시간대에 거친다 | 같은 오븐에서 연달아 구운 25판 |
| 검사 샘플링 | 비싼 검사 장비로 로트에서 몇 장만 골라 검사 | 25판 중 몇 판만 맛보기 |
| 웨이퍼맵 | die별 정상/불량을 웨이퍼 모양대로 그린 그림 | 판 위에서 탄 쿠키 위치 지도 |

오븐 온도가 틀어지면 그 오븐에서 나온 판이 한꺼번에 탄다. 마찬가지로 장비 문제가 생기면 같은 로트 웨이퍼가 함께 망가지는 경향이 있어서, 몇 장만 봐도 로트 전체를 짐작할 수 있다. 이것이 적응형 샘플링이 고정 샘플링보다 나을 수 있는 이유다.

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
| 표 형식 RL | MC control (lec3), SARSA · Q-learning (lec4), Double Q-learning |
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

`run_experiments`는 작업마다 `results/<실험>/runs/<작업>.json`을 쓰고 이미 있는 작업은 건너뛴다(`--rerun`으로 다시 실행). Apple M3 CPU 7프로세스로 1,230개 작업이 약 2시간 걸린다. 특정 방법만 돌리려면 `--only qlearning dqn`처럼 쓴다.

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
- A. Wald, "Sequential Tests of Statistical Hypotheses," *Annals of Mathematical Statistics* 16(2), 1945. (SPRT)

위 Dekhovich 등의 연구는 **웨이퍼 한 장 안에서** 어디를 측정할지 고른다. 이 프로젝트는 **로트(25장) 단위로** 몇 장을 검사하고 언제 로트를 통과·보류할지 고르는 다른 문제다.
