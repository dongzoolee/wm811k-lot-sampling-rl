from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pptx.slide import Slide
from pptx.util import Inches

from report.deck import ACCENT, BODY_TOP, HEIGHT, INK_2, MARGIN, MUTED, NEGATIVE, WIDTH, Deck, Line, Run, add_image, add_paragraphs, add_table, add_text

ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT / "results" / "eda"
FIG = ROOT / "results" / "figures"
OUT = ROOT / "report" / "lot_sampling_rl_report.pptx"
REPO = "https://github.com/dongzoolee/wm811k-lot-sampling-rl"
CONTENT_W = WIDTH - 2 * MARGIN


def stat(slide: Slide, value: str, label: str, left: float, top: float, width: float = 3.6, color: Any = ACCENT) -> None:
    add_text(slide, value, Inches(left), Inches(top), Inches(width), Inches(0.9), size=40, bold=True, color=color)
    add_text(slide, label, Inches(left), Inches(top + 0.85), Inches(width), Inches(0.8), size=13, color=INK_2)


def figure_slide(deck: Deck, title: str, image: Path, bullets: list[Line], notes: str, image_width: float = 8.3) -> Slide:
    slide = deck.content(title, notes)
    add_image(slide, image, MARGIN, BODY_TOP, Inches(image_width), HEIGHT - BODY_TOP - Inches(0.75), align="left")
    left = MARGIN + Inches(image_width + 0.35)
    add_paragraphs(slide, bullets, left, BODY_TOP + Inches(0.1), WIDTH - left - MARGIN, Inches(5.2), size=15)
    return slide


def wide_figure_slide(deck: Deck, title: str, image: Path, caption: list[Line], notes: str, image_height: float = 4.3) -> Slide:
    slide = deck.content(title, notes)
    _, _, _, h = add_image(slide, image, MARGIN, BODY_TOP, CONTENT_W, Inches(image_height))
    add_paragraphs(slide, caption, MARGIN, BODY_TOP + h + Inches(0.25), CONTENT_W, Inches(1.6), size=15)
    return slide


def title_slide(deck: Deck) -> None:
    slide = deck.blank()
    add_text(slide, "CSEG516 강화학습 텀프로젝트", MARGIN, Inches(1.2), CONTENT_W, Inches(0.5), size=16, color=ACCENT, bold=True)
    add_text(slide, "로트 단위 적응형 웨이퍼 검사 샘플링을\n강화학습으로 배우기", MARGIN, Inches(1.8), CONTENT_W, Inches(1.9), size=40, bold=True)
    add_text(slide, "WM-811K 웨이퍼맵으로 만든 검사 환경에서 DP 최적 정책과 model-free RL 비교", MARGIN, Inches(3.75), CONTENT_W, Inches(0.6), size=18, color=INK_2)
    add_paragraphs(
        slide,
        [[Run("20201612 이동주", bold=True)], [Run("GitHub  "), Run(REPO, color=ACCENT)], "2026년 12월"],
        MARGIN,
        Inches(5.0),
        CONTENT_W,
        Inches(1.5),
        size=16,
        bullet=False,
        space_after=6,
    )


def background_slides(deck: Deck, eda: dict[str, Any]) -> None:
    slide = deck.content(
        "문제: 비싼 검사 장비로 로트의 몇 장만 볼 수 있다",
        "웨이퍼 25장이 한 상자(로트)로 같은 장비를 함께 거친다. 장비 이상이 생기면 같은 로트가 함께 망가지는 경향이 있다. 검사는 비싸서 몇 장만 본다.",
    )
    add_image(slide, EDA / "fig_example_lot.png", MARGIN, BODY_TOP, Inches(7.4), Inches(3.0), align="left")
    add_paragraphs(
        slide,
        [
            [Run("웨이퍼", bold=True), Run(": 칩(die) 수백~수천 개를 한꺼번에 만드는 지름 30cm 실리콘 판")],
            [Run("로트(lot)", bold=True), Run(": 웨이퍼 25장 묶음. 한 상자(FOUP)에 담겨 같은 장비를 비슷한 시간대에 거친다")],
            [Run("검사 샘플링", bold=True), Run(": 검사 장비가 비싸고 느려서 로트에서 몇 장만 골라 본다. 보통 1·13·25번처럼 위치를 고정한다")],
            [Run("고정 샘플링의 한계", bold=True), Run(": 불량 로트를 놓치거나, 멀쩡한 로트에 검사를 낭비한다")],
        ],
        MARGIN + Inches(7.7),
        BODY_TOP,
        CONTENT_W - Inches(7.7),
        Inches(4.5),
        size=15,
    )
    add_text(
        slide,
        [
            Run("목표", bold=True, color=ACCENT),
            Run("  검사 결과를 보면서 '한 장 더 볼지, 통과시킬지, 로트 전체를 잡아 둘지'를 고르는 정책을 학습해, 같은 검사량으로 불량을 더 많이 잡는다"),
        ],
        MARGIN,
        Inches(5.0),
        Inches(7.3),
        Inches(1.4),
        size=16,
    )
    add_text(
        slide, "그림: WM-811K의 실제 로트 하나. 빨간 점이 불량 die, 제목이 빨간 웨이퍼가 패턴 불량 웨이퍼", MARGIN, Inches(4.55), Inches(7.4), Inches(0.4), size=11, color=MUTED
    )

    slide = deck.content(
        "데이터: WM-811K 웨이퍼맵 81만 장",
        "WM-811K는 실제 팹의 웨이퍼맵 811,457장이다. die마다 0(없음), 1(정상), 2(불량). 라벨은 약 17만 장에만 있고 none이 대부분이다.",
    )
    stat(slide, f"{eda['wafers']:,}", "웨이퍼맵 (die별 0 없음 / 1 정상 / 2 불량)", 0.6, 1.5)
    stat(slide, f"{eda['lots']:,}", "로트 (lotName 기준)", 0.6, 3.0)
    stat(slide, f"{eda['labeled_wafers']:,}", "패턴 라벨이 있는 웨이퍼 (8개 패턴 + none)", 0.6, 4.5)
    add_image(slide, EDA / "fig_pattern_examples.png", Inches(4.6), Inches(1.45), Inches(8.1), Inches(1.6))
    add_image(slide, EDA / "fig_lot_size.png", Inches(4.6), Inches(3.25), Inches(4.0), Inches(2.6))
    add_image(slide, EDA / "fig_label_coverage.png", Inches(8.75), Inches(3.4), Inches(4.0), Inches(2.4))
    add_text(
        slide,
        [
            Run("중요한 가정  ", bold=True, color=NEGATIVE),
            Run("WM-811K는 공정이 끝난 뒤 모든 칩을 전기 테스트한 결과다. 이 프로젝트는 이 웨이퍼맵을 '공정 중간 검사 결과'의 대용으로 가정한다."),
        ],
        Inches(4.6),
        Inches(6.15),
        Inches(8.1),
        Inches(0.8),
        size=14,
    )


def correlation_slides(deck: Deck, eda: dict[str, Any]) -> None:
    lab = eda["correlation"]["label"]
    fail = eda["correlation"]["failrate"]
    figure_slide(
        deck,
        "같은 로트의 불량은 함께 몰려 온다",
        EDA / "fig_defects_per_lot.png",
        [
            [Run("불량 0장 로트 ", bold=True), Run(f"{lab['p_lot_zero_observed']:.1%}", bold=True, color=ACCENT), Run(f" (웨이퍼가 독립이면 {lab['p_lot_zero_binomial']:.1%})")],
            [Run("25장 모두 불량 ", bold=True), Run(f"{lab['p_lot_all_observed']:.1%}"), Run(" (독립이면 사실상 0)")],
            [Run("한 장이 불량이면 같은 로트 다른 웨이퍼의 불량 확률 "), Run(f"{lab['p_defect']:.1%} → {lab['p_defect_given_same_lot_defect']:.1%}", bold=True, color=ACCENT)],
            f"분산이 이항분포의 {lab['variance_ratio_vs_binomial']:.1f}배, 급내상관 {lab['icc']:.2f}",
            f"die 불량률 > 0.2 기준도 같다: {fail['p_defect']:.1%} → {fail['p_defect_given_same_lot_defect']:.1%}",
            [Run("→ 몇 장만 봐도 로트 전체를 꽤 짐작할 수 있다 = 적응형 정책이 유리", bold=True)],
        ],
        "막대가 실제, 주황 선이 독립 가정의 이항분포, 초록 선이 베타-이항 적합이다. 로그 축이다. 실제 분포는 0장과 "
        "25장 양 끝에 몰린 U자라 베타-이항도 잘 못 맞춘다. 이것이 뒤에서 베타-이항 DP가 경험적 DP보다 못한 이유다.",
        image_width=8.0,
    )
    pattern = eda["pattern_conditional"]
    figure_slide(
        deck,
        "어떤 패턴이 보였는지가 로트 위험을 알려 준다",
        EDA / "fig_conditional.png",
        [
            [
                Run("Edge-Ring", bold=True),
                Run(" 이 보이면 같은 로트 나머지의 "),
                Run(f"{pattern['Edge-Ring']['p_other_defect']:.0%}", bold=True, color=ACCENT),
                Run("가 불량 (장비 문제)"),
            ],
            [Run("Scratch", bold=True), Run(f" 는 {pattern['Scratch']['p_other_defect']:.0%}뿐 (한 장만의 사고)")],
            "정상 웨이퍼라도 die 불량률이 높으면 나머지 불량 확률이 2배 이상",
            "제품(웨이퍼 크기)마다 불량률이 1%~100%로 크게 다르다",
            [Run("→ 확장 state(패턴·불량률·제품)를 쓰는 신경망 RL의 근거", bold=True)],
        ],
        "왼쪽은 두 불량 기준 모두에서 조건부 확률이 크게 오른다는 것, 오른쪽은 첫 불량 웨이퍼의 패턴에 따라 같은 로트 나머지의 불량률이 6%~93%로 갈린다는 것을 보여준다.",
        image_width=8.6,
    )
    slide = deck.content("웨이퍼 순서는 상관없다: 로트 안 웨이퍼는 교환 가능", "waferIndex 순서로 k칸 떨어진 웨이퍼의 조건부 불량률이 k와 무관하고, 무작위로 섞은 순서와 같다.")
    add_image(slide, EDA / "fig_order_offset.png", MARGIN, BODY_TOP, Inches(7.2), Inches(3.6), align="left")
    add_paragraphs(
        slide,
        [
            "waferIndex로 바로 옆 웨이퍼든 20칸 떨어진 웨이퍼든 조건부 불량률이 약 0.58로 같다",
            "→ 검사 순서를 1·13·25처럼 퍼뜨려도 이득이 없다",
            [Run("→ (검사 수 t, 찾은 불량 수 d)가 충분 통계량", bold=True), Run(": 표 형식 state는 (t, d)로 충분하고, 직전 결과는 정보가 없다")],
            "웨이퍼 순서는 로트마다 무작위로 섞어 환경을 만든다 (waferIndex 순서는 보조 실험)",
        ],
        MARGIN + Inches(7.5),
        BODY_TOP,
        CONTENT_W - Inches(7.5),
        Inches(4.5),
        size=15,
    )


def design_slides(deck: Deck, sizes: dict[str, tuple[int, int, int]]) -> None:
    slide = deck.content("전처리와 분할", "두 가지 불량 정의로 실험한다. 라벨 기준이 주 실험, die 불량률 기준이 견고성 확인이다.")
    rows = [
        ["", "라벨 기준 (주 실험)", "die 불량률 기준 (보조 실험)"],
        ["불량 웨이퍼", "failureType이 none이 아닌 웨이퍼 (8개 패턴)", "불량 die 비율 > 0.2 (라벨 불필요)"],
        ["사용 로트", "25장이고 모든 웨이퍼에 라벨이 있는 로트", "25장 로트 전체"],
        ["로트 수 (train / val / test)", "{:,} / {:,} / {:,}".format(*sizes["label"]), "{:,} / {:,} / {:,}".format(*sizes["failrate"])],
        ["웨이퍼 불량률", "10.9%", "8.4%"],
        ["확장 state", "패턴 + die 불량률 + 제품", "die 불량률 + 제품 (패턴 없음)"],
    ]
    add_table(slide, rows, MARGIN, BODY_TOP, CONTENT_W, [2.2, 4.0, 4.0], size=14, row_height=0.5)
    add_paragraphs(
        slide,
        [
            [Run("로트 단위 분할 60 / 20 / 20", bold=True), Run(": 같은 로트가 train과 test에 섞이면 결과가 부풀어서, 웨이퍼가 아니라 로트 ID로 나눈다")],
            [Run("seed 5개 = 분할 5개", bold=True), Run(": seed마다 로트 분할, 학습 난수, 평가 순서가 모두 바뀐다. 신뢰구간에 데이터 분할 변동까지 들어간다")],
            [Run("제품 사전 불량률", bold=True), Run(": 웨이퍼 die 수로 제품을 구분하고, train 로트만으로 불량률을 계산 (test 누수 없음)")],
            "일부만 라벨된 로트 6,077개는 라벨된 웨이퍼에 패턴이 더 많아(20% vs 12%) 선택 편향이 있어 뺀다",
        ],
        MARGIN,
        Inches(4.75),
        CONTENT_W,
        Inches(2.2),
        size=15,
    )

    slide = deck.content("MDP 설계: 로트 하나가 에피소드 하나", "보상은 비용의 음수다. 검사 비용을 1로 두고, 불량 웨이퍼 한 장을 놓치는 비용을 비율 c_escape / c_insp 로 둔다.")
    cols = [
        (
            "State",
            [
                "표 형식: (검사한 장 수 t, 찾은 불량 수 d)  →  351개 상태",
                "확장(신경망): 23차원 벡터",
                "· t/25, d/25, d/t, 직전 결과",
                "· 찾은 패턴 종류 8비트",
                "· 평균·최대 die 불량률, 동심원 4구간 불량률",
                "· 제품 사전 불량률, log(die 수)",
            ],
        ),
        ("Action", ["INSPECT  다음 웨이퍼 검사", "RELEASE  남은 웨이퍼를 검사 없이 통과", "HOLD  로트 전수 검사 (남은 장 전부 검사, 불량 전부 잡음)"]),
        (
            "Reward",
            [
                "INSPECT  -c_insp (= -1)",
                "RELEASE  -c_escape x (놓친 불량 장수)",
                "HOLD  -c_insp x (남은 장수)",
                "25장을 다 보면 자동 종료",
                "핵심 하이퍼파라미터: 비율 c_escape / c_insp ∈ {2, 5, 10, 20, 50}",
            ],
        ),
    ]
    width = (CONTENT_W - Inches(0.6)) // 3
    for i, (head, lines) in enumerate(cols):
        left = MARGIN + i * (width + Inches(0.3))
        add_text(slide, head, left, BODY_TOP, width, Inches(0.5), size=20, bold=True, color=ACCENT)
        add_paragraphs(slide, lines, left, BODY_TOP + Inches(0.6), width, Inches(4.0), size=15, bullet=False, space_after=7)
    add_text(
        slide,
        "목적 = 로트당 기대 비용 최소화 (γ = 1, 최대 26스텝). HOLD는 남은 웨이퍼를 하나씩 INSPECT 하는 것과 비용이 같아서, 결과에서는 '25장 모두 검사된 로트'를 전수 검사로 센다.",
        MARGIN,
        Inches(6.1),
        CONTENT_W,
        Inches(0.8),
        size=14,
        color=INK_2,
    )

    slide = deck.content("비교한 방법: 규칙 → 모델 기반 DP → 표 형식 RL → 신경망 RL", "모든 방법이 같은 환경, 같은 test 에피소드에서 평가된다.")
    rows = [
        ["분류", "방법", "핵심"],
        ["고정 규칙", "검사 안 함, 전수 검사, 고정 3장(반응 없음), 무작위 k장 + 보류, 1·13·25번 + 보류", "현장에서 흔한 고정 샘플링"],
        ["튜닝 규칙", "규칙 (처음 m장, 불량 r개 이상이면 HOLD) / SPRT (순차 확률비 검정)", "m·r, α·β·최대 검사 수를 val로 튜닝"],
        ["모델 기반 DP", "로트 불량 장수 K의 사전분포 → 초기하 사후분포 → Value Iteration", "이항 / 베타-이항 / 경험적 / 제품 위험군 4개별 경험적"],
        ["표 형식 RL", "MC control, SARSA, Q-learning, Double Q-learning", "state (t, d), 150k 에피소드, α 0.05, ε 1 → 0.05"],
        ["신경망 RL", "DQN (Double), REINFORCE with baseline, A2C", "23차원 확장 state, MLP 128x128"],
    ]
    add_table(slide, rows, MARGIN, BODY_TOP, CONTENT_W, [1.6, 6.0, 4.4], size=14, row_height=0.62)
    add_text(
        slide,
        "DP의 '최적'은 train 데이터로 맞춘 모델 아래의 최적이다. model-free RL은 모델 없이 같은 train "
        "로트에서 직접 배운다. 모델이 맞으면 DP가 상한이고, 모델이 틀리거나 RL이 더 많은 정보를 보면 RL이 이길 수 있다.",
        MARGIN,
        Inches(5.5),
        CONTENT_W,
        Inches(1.0),
        size=15,
    )


def hyper_slide(deck: Deck) -> None:
    slide = deck.content("알고리즘 세부와 하이퍼파라미터", "기본값은 val 비용으로 정했고, 주요 값은 하이퍼파라미터 실험에서 비교한다.")
    rows = [
        ["알고리즘", "업데이트", "하이퍼파라미터 (기본값)"],
        ["Value Iteration", "V(s) ← max_a Σ p (r + γ V(s'))", "γ = 1, 수렴 기준 1e-10 (보통 27회)"],
        ["MC control", "every-visit 반환값 G로 Q 갱신", "α 0.05, ε 1 → 0.05 (에피소드 80%에서 선형 감소), 150k 에피소드"],
        ["SARSA / Q-learning", "r + γ Q(s', a') / r + γ max Q(s', ·)", "위와 같음, Q 초기값 0"],
        ["Double Q-learning", "Q1, Q2를 번갈아 갱신 (선택과 평가 분리)", "위와 같음"],
        ["DQN", "Double DQN 타깃, Huber 손실, 리플레이 10만", "Adam 5e-4, 배치 128, 타깃 동기화 1000 업데이트, ε 1 → 0.02, 40k 에피소드"],
        ["REINFORCE", "반환값 - V(s) 기준선, 어드밴티지 정규화", "배치 64 에피소드, Adam 5e-4 / 가치 1e-3, 엔트로피 0.01, 150k 에피소드"],
        ["A2C", "TD(0) 어드밴티지 r + γV(s') - V(s)", "REINFORCE와 같음"],
    ]
    add_table(slide, rows, MARGIN, BODY_TOP, CONTENT_W, [2.2, 4.6, 5.6], size=13, row_height=0.55)
    add_text(
        slide,
        "신경망 보상은 1 / 비율로 스케일 (불량 1장 놓침 = -1). 모든 신경망은 은닉층 128 x 128 ReLU MLP, CPU 1스레드로 학습.",
        MARGIN,
        Inches(6.1),
        CONTENT_W,
        Inches(0.6),
        size=14,
        color=INK_2,
    )


def setup_slide(deck: Deck) -> None:
    slide = deck.content("실험 셋업과 평가 지표", "test 로트마다 웨이퍼 순서를 4번 섞어 평가한다. 신뢰구간은 seed 5개의 평균에 t-분포를 쓴다.")
    add_paragraphs(
        slide,
        [
            [Run("로트당 비용", bold=True), Run(" = 검사 장수 + 비율 x 놓친 불량 장수 (주 지표, 낮을수록 좋음)")],
            [Run("검사율", bold=True), Run(" = 검사한 웨이퍼 / 전체 웨이퍼")],
            [Run("escape rate", bold=True), Run(" = 놓친 불량 웨이퍼 / 전체 불량 웨이퍼")],
            [Run("불량 로트 escape", bold=True), Run(" = 불량 로트 중 한 장이라도 놓친 로트 비율")],
        ],
        MARGIN,
        BODY_TOP,
        Inches(6.0),
        Inches(3.0),
        size=16,
    )
    add_paragraphs(
        slide,
        [
            [Run("seed 5개", bold=True), Run(" x 비용 비율 5개 x 방법 20개 + 하이퍼파라미터·state 구성·순서·불량 기준 실험 = 1,230회 실행")],
            [Run("튜닝은 val, 보고는 test", bold=True), Run(": 규칙·SPRT 파라미터도 비율마다 val 비용으로 고른다")],
            [Run("95% 신뢰구간", bold=True), Run(": seed별 test 값 5개의 평균 ± t(0.975, 4) x s / √5")],
            [Run("짝 비교", bold=True), Run(": 같은 seed(같은 분할, 같은 test 에피소드)의 DP (경험적 사전) 대비 비용 차이 %")],
            [Run("환경", bold=True), Run(": Apple M3 CPU 7프로세스, PyTorch 2.15, gymnasium 1.4")],
        ],
        MARGIN + Inches(6.4),
        BODY_TOP,
        CONTENT_W - Inches(6.4),
        Inches(4.5),
        size=15,
    )


def table_rows(path: Path, keys: list[str], ratios: list[float]) -> list[list[str]]:
    table = pd.read_csv(path)
    rows = [["방법"] + [f"비율 {r:g}" for r in ratios]]
    for key in keys:
        sub = table[table["key"] == key]
        if sub.empty:
            continue
        cells = [str(sub["method"].iloc[0])]
        for r in ratios:
            row = sub[sub["ratio"] == r]
            cells.append("-" if row.empty else f"{row['cost_mean'].iloc[0]:.2f} ± {row['cost_ci95'].iloc[0]:.2f}")
        rows.append(cells)
    return rows


def load_json(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def cost_lookup(path: Path) -> dict[tuple[str, float], tuple[float, float, float]]:
    table = pd.read_csv(path)
    return {(str(r.key), float(r.ratio)): (float(r.cost_mean), float(r.cost_ci95), float(r.vs_dp_empirical_pct)) for r in table.itertuples()}


def pct(value: float) -> str:
    return f"{value:+.1f}%"


def results_table_slide(deck: Deck, path: Path, title: str, keys: list[str], notes: str) -> None:
    ratios = [2.0, 5.0, 10.0, 20.0, 50.0]
    lookup = cost_lookup(path)
    table = pd.read_csv(path)
    names = {str(r.key): str(r.method) for r in table.itertuples()}
    rows = [["방법"] + [f"비율 {r:g}" for r in ratios]]
    best = {r: min((lookup[(k, r)][0], k) for k in keys if (k, r) in lookup)[1] for r in ratios}
    bold_cells: list[tuple[int, int]] = []
    for i, key in enumerate([k for k in keys if k in names], start=1):
        cells = [names[key]]
        for j, r in enumerate(ratios, start=1):
            if (key, r) not in lookup:
                cells.append("-")
                continue
            mean, half, _ = lookup[(key, r)]
            cells.append(f"{mean:.2f} ± {half:.2f}")
            if best[r] == key:
                bold_cells.append((i, j))
        rows.append(cells)
    slide = deck.content(title, notes)
    add_table(slide, rows, MARGIN, BODY_TOP, CONTENT_W, [3.2, 1.8, 1.8, 1.8, 1.8, 1.8], size=13, row_height=0.4, bold_cells=bold_cells)
    add_text(
        slide,
        "test 로트당 평균 비용 (검사 1장 = 1, 낮을수록 좋음) ± 95% 신뢰구간, seed 5개. 굵은 파란 글씨가 비율별 최저 비용.",
        MARGIN,
        BODY_TOP + Inches(0.4 * len(rows) + 0.15),
        CONTENT_W,
        Inches(0.5),
        size=12,
        color=MUTED,
    )
