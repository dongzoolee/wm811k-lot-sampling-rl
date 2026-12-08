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
        "쿠키 비유로 시작하면 쉽다. 같은 오븐에서 구운 25판 중 몇 판만 맛볼 때, 첫 판이 탔으면 더 맛보거나 전부 버리고 멀쩡하면 일찍 출하한다. 맛보는 개수를 상황에 맞게 바꾸는 것이 이 프로젝트다.",
    )
    add_image(slide, EDA / "fig_example_lot.png", MARGIN, BODY_TOP, Inches(7.4), Inches(3.0), align="left")
    add_text(
        slide,
        "그림: WM-811K의 실제 로트 하나(웨이퍼 25장). 빨간 점이 불량 die, 제목이 빨간 8장이 불량 웨이퍼",
        MARGIN,
        Inches(4.55),
        Inches(7.4),
        Inches(0.4),
        size=11,
        color=MUTED,
    )
    add_paragraphs(
        slide,
        [
            [Run("상황", bold=True, color=ACCENT, size=18)],
            "웨이퍼(칩 수백~수천 개가 박힌 실리콘 판) 25장을 한 상자(로트)에 담아 같은 장비를 함께 거치게 한다",
            "그래서 장비에 문제가 생기면 같은 로트가 한꺼번에 망가지기 쉽다",
            [Run("문제", bold=True, color=ACCENT, size=18)],
            "검사 장비는 비싸고 느려서 25장 중 몇 장만 본다. 보통 1·13·25번처럼 위치를 정해 둔다",
            "그러면 불량 로트인데 고른 웨이퍼가 멀쩡해서 통과시키거나, 멀쩡한 로트에도 똑같이 검사를 쓴다",
        ],
        MARGIN + Inches(7.7),
        BODY_TOP,
        CONTENT_W - Inches(7.7),
        Inches(4.8),
        size=15,
        headers=(0, 3),
    )
    add_text(
        slide,
        [
            Run("목표", bold=True, color=ACCENT),
            Run(
                "  한 장씩 결과를 보며 한 장 더 볼지(INSPECT), 남은 웨이퍼를 통과시킬지(RELEASE), 로트를 전수 검사할지(HOLD)를 그때그때 고르는 규칙을 강화학습으로 배워 같은 검사량으로 불량을 더 많이 잡는다"
            ),
        ],
        MARGIN,
        Inches(5.0),
        Inches(7.3),
        Inches(1.2),
        size=16,
    )
    add_text(
        slide,
        "비유: 같은 오븐에서 구운 쿠키 25판 중 몇 판만 맛본다. 첫 판이 탔으면 더 맛보거나 전부 버리고, 멀쩡하면 일찍 출하한다",
        MARGIN,
        Inches(6.3),
        Inches(7.3),
        Inches(0.6),
        size=13,
        color=INK_2,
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
            Run("WM-811K는 공정이 끝난 뒤 모든 칩을 전기 테스트한 결과다. 이 프로젝트에서는 웨이퍼맵을 '공정 중간 검사 결과'의 대용으로 가정한다."),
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
        "25장 양 끝에 몰린 U자라 베타-이항도 잘 못 맞춘다. 뒤에서 베타-이항 DP가 경험적 DP보다 못한 것도 이 때문이다.",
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
        "왼쪽: 두 불량 기준 모두에서 조건부 확률이 크게 오른다. 오른쪽: 첫 불량 웨이퍼의 패턴에 따라 같은 로트 나머지의 불량률이 6%~93%로 갈린다.",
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
            [Run("로트 단위 분할 60 / 20 / 20", bold=True), Run(": 같은 로트가 train과 test에 섞이면 결과가 부풀어서 웨이퍼가 아니라 로트 ID로 나눈다")],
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
        "목적 = 로트당 기대 비용 최소화 (γ = 1, 최대 26스텝). HOLD는 남은 웨이퍼를 하나씩 INSPECT 하는 것과 비용이 같아서 결과에서는 '25장 모두 검사된 로트'를 전수 검사로 센다.",
        MARGIN,
        Inches(6.1),
        CONTENT_W,
        Inches(0.8),
        size=14,
        color=INK_2,
    )

    slide = deck.content("비교한 방법: 규칙 → 모델 기반 DP → 표 형식 RL → 신경망 RL", "모든 방법을 같은 환경, 같은 test 에피소드에서 평가한다.")
    rows = [
        ["분류", "방법", "핵심"],
        ["고정 규칙", "검사 안 함, 전수 검사, 고정 3장(반응 없음), 무작위 k장 + 보류, 1·13·25번 + 보류", "현장에서 흔한 고정 샘플링"],
        ["튜닝 규칙", "규칙 (처음 m장, 불량 r개 이상이면 HOLD) / SPRT (순차 확률비 검정)", "m·r, α·β·최대 검사 수를 val로 튜닝"],
        ["모델 기반 DP", "로트 불량 장수 K의 사전분포 → 초기하 사후분포 → Value Iteration", "이항 / 베타-이항 / 경험적 / 제품 위험군 4개별 경험적"],
        ["표 형식 RL", "MC control, SARSA, Q-learning, Double Q-learning", "state (t, d), ε 1 → 0.05, α 0.05·15만 / α 0.01·50만 에피소드"],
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
        ["MC control", "every-visit 반환값 G로 Q 갱신", "α 0.05·15만 또는 α 0.01·50만 에피소드, ε 1 → 0.05 (에피소드 80%에서 선형 감소)"],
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
            [Run("seed 5개", bold=True), Run(" x 비용 비율 5개 x 방법 24개 + 하이퍼파라미터·state 구성·순서·불량 기준 실험 = 1,430회 실행")],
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
    add_table(slide, rows, MARGIN, BODY_TOP - Inches(0.1), CONTENT_W, [3.2, 1.8, 1.8, 1.8, 1.8, 1.8], size=12, row_height=0.35, bold_cells=bold_cells)
    add_text(
        slide,
        "test 로트당 평균 비용 (검사 1장 = 1, 낮을수록 좋음) ± 95% 신뢰구간, seed 5개. 굵은 파란 글씨가 비율별 최저 비용.",
        MARGIN,
        BODY_TOP + Inches(0.35 * len(rows) + 0.05),
        CONTENT_W,
        Inches(0.5),
        size=12,
        color=MUTED,
    )


def two_image_slide(deck: Deck, title: str, left_image: Path, right_image: Path, caption: list[Line], notes: str, split: float = 0.55) -> None:
    slide = deck.content(title, notes)
    left_w = int(CONTENT_W * split) - Inches(0.15)
    right_w = CONTENT_W - left_w - Inches(0.3)
    _, _, _, h1 = add_image(slide, left_image, MARGIN, BODY_TOP, left_w, Inches(3.9))
    _, _, _, h2 = add_image(slide, right_image, MARGIN + left_w + Inches(0.3), BODY_TOP, right_w, Inches(3.9))
    add_paragraphs(slide, caption, MARGIN, BODY_TOP + max(h1, h2) + Inches(0.25), CONTENT_W, Inches(1.5), size=15)


def text_slide(deck: Deck, title: str, columns: list[tuple[str, list[Line]]], notes: str) -> None:
    slide = deck.content(title, notes)
    gap = Inches(0.4)
    width = (CONTENT_W - gap * (len(columns) - 1)) // len(columns)
    for i, (head, lines) in enumerate(columns):
        left = MARGIN + i * (width + gap)
        add_text(slide, head, left, BODY_TOP, width, Inches(0.5), size=20, bold=True, color=ACCENT)
        add_paragraphs(slide, lines, left, BODY_TOP + Inches(0.65), width, Inches(4.9), size=15)


def related_slide(deck: Deck) -> None:
    slide = deck.content("관련 연구와 이 프로젝트의 위치", "기존 RL 검사 연구는 웨이퍼 한 장 안의 측정 위치를 고른다. 이 프로젝트는 로트 단위다.")
    add_paragraphs(
        slide,
        [
            [Run("웨이퍼 한 장 안에서 어디를 볼지", bold=True)],
            "Dekhovich, Soloviev, Verhaegen, Sequential wafer map inspection via feedback loop with RL, Expert Systems with Applications 275:126996, 2025",
            "Dekhovich, Soloviev, SupConWI-RL, ICCV Workshops 2025",
            "Dekhovich, Smith, Soloviev, UFLD, arXiv 2610.40421, 2026: MixedWM38 패치 169개 중 다음 패치를 PPO로 고르고 conformal prediction으로 멈춤. 보상 '맞히면 1 - c, 틀리면 -c'",
            [Run("로트·칩 단위 검사 전략", bold=True)],
            "US 11,740,560, Method for determining an inspection strategy for a group of substrates (로트당 검사 장수를 RL로 결정)",
            "A Reinforcement Learning Framework for Good die in bad neighborhood, DATE (die 단위 스크리닝을 DQN으로)",
            [Run("고전적 순차 검정과 데이터", bold=True)],
            "Wald, Sequential Tests of Statistical Hypotheses, Ann. Math. Statist. 1945 (SPRT)",
            "Wu, Jang, Chen, Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets, IEEE TSM 2015 (WM-811K)",
            "Kaggle 노트북 loozin/wm-811k-wafermap: 패턴 웨이퍼 25,519장을 59차원 특징(밀도·Radon·기하) + One-vs-One LinearSVC로 분류(test 정확도 79%). 웨이퍼 단위 분류라 로트 정보는 쓰지 않는다",
        ],
        MARGIN,
        BODY_TOP,
        CONTENT_W,
        Inches(5.4),
        size=14,
        space_after=5,
        headers=(0, 4, 7),
    )


SLOW = "a0.01-500k"


def results_slides(deck: Deck, summary: dict[str, Any]) -> None:
    main = cost_lookup(FIG / "table_main.csv")
    hp = summary.get("hparams", {})
    order = summary.get("order", {})

    def rel(table: dict[tuple[str, float], tuple[float, float, float]], key: str, ratio: float) -> str:
        return pct(table[(key, ratio)][2]) if (key, ratio) in table else "-"

    def cost(table: dict[tuple[str, float], tuple[float, float, float]], key: str, ratio: float) -> str:
        return f"{table[(key, ratio)][0]:.2f}" if (key, ratio) in table else "-"

    figure_slide(
        deck,
        "결과 1: 고정 샘플링보다 적응형 정책이 덜 놓친다",
        FIG / "fig_pareto_main.png",
        [
            "왼쪽 아래로 갈수록 좋다 (적게 검사하고 적게 놓침)",
            [
                Run("1·13·25번 고정 샘플링 + 보류", bold=True),
                Run(f"은 기준 DP보다 비용이 비율 5에서 {rel(main, 'fixed_slots:1-13-25', 5.0)}, 비율 10에서 {rel(main, 'fixed_slots:1-13-25', 10.0)}"),
            ],
            [Run("제품 위험군 DP와 신경망 RL", bold=True), Run("이 같은 검사율에서 escape rate가 가장 낮은 경계를 만든다")],
            "비율 50에서는 좋은 방법이 모두 전수 검사(검사율 1)로 간다. 불량 1~2장짜리 로트를 샘플링으로는 못 잡기 때문이다",
        ],
        "점 하나가 한 방법의 한 비용 비율(seed 5개 평균)이다. 비율이 커질수록 점이 오른쪽 아래로 이동한다. 선은 파라미터를 바꿔 가며 그린 각 방법군의 경계다.",
        image_width=8.0,
    )
    results_table_slide(
        deck,
        FIG / "table_main.csv",
        "결과 2: 비용 비율별 로트당 비용 (라벨 기준, test)",
        [
            "fixed_slots:1-13-25",
            "rule_tuned",
            "sprt_tuned",
            "dp_betabinom",
            "dp_empirical",
            "dp_product",
            "qlearning",
            f"mc:{SLOW}",
            f"qlearning:{SLOW}",
            f"double_q:{SLOW}",
            "dqn",
            "reinforce",
            "a2c",
        ],
        "표 형식 RL은 (t, d)만 보므로 같은 state의 DP (경험적 사전)이 사실상 상한이다. 신경망 RL과 제품 위험군 DP는 제품 정보를 더 쓴다. 전체 표는 README와 results/figures/table_main.md에 있다.",
    )
    wide_figure_slide(
        deck,
        "결과 3: 기준 DP 대비 비용 (같은 seed끼리 짝 비교)",
        FIG / "fig_relative_main_compact.png",
        [
            [
                Run("모델 기반 DP", bold=True),
                Run(
                    f": 경험적 사전이 베타-이항(비율 5에서 {rel(main, 'dp_betabinom', 5.0)})과 독립 이항(같은 비율 {rel(main, 'dp_binomial', 5.0)})을 이긴다. 모델이 틀리면 '최적'도 틀린다"
                ),
            ],
            [Run("튜닝한 규칙·SPRT", bold=True), Run(f"는 기준 DP와 1~2% 차이로 강하다 (SPRT 비율 10: {rel(main, 'sprt_tuned', 10.0)})")],
            [
                Run("신경망 RL", bold=True),
                Run(f"은 기준 DP보다 싸다 (DQN 비율 2: {rel(main, 'dqn', 2.0)}, REINFORCE 비율 20: {rel(main, 'reinforce', 20.0)}). 제품 위험군 DP와는 비슷하다"),
            ],
        ],
        "0보다 왼쪽이면 DP (경험적 사전)보다 비용이 낮다. 막대는 seed 5개 짝 차이의 95% 신뢰구간이다. 축 밖의 값은 오른쪽 끝 삼각형과 숫자로 표시했다.",
        image_height=3.75,
    )
    wide_figure_slide(
        deck,
        "결과 4: 학습 곡선 (비용 비율 10, val, seed 5개 평균 ± 95% CI)",
        FIG / "fig_learning_main.png",
        [
            f"표 형식 RL은 α 0.05에서 흔들리며 기준 DP 위에 머문다. α 0.01, 50만 에피소드면 DP에 다가간다 (test: MC {rel(main, 'mc:' + SLOW, 10.0)}, Double Q {rel(main, 'double_q:' + SLOW, 10.0)})",
            "신경망 RL은 제품 정보 덕분에 몇천 에피소드 만에 기준 DP 아래로 내려간다",
        ],
        "가로선은 val 기준 DP 비용이다. 표 형식 RL의 큰 신뢰구간은 일부 seed가 전수 검사로 빠진 결과다.",
        image_height=3.9,
    )
    bias = summary.get("bias", {})

    def bias_text(key: str, ratio: int) -> str:
        value = bias.get(f"{key}@{ratio}")
        return f"{value[0]:+.1f} ± {value[1]:.1f}%" if value else "-"

    two_image_slide(
        deck,
        "결과 5: 표 형식 RL은 왜 더 오래 검사하나",
        FIG / "fig_policy_maps.png",
        FIG / "fig_value_bias.png",
        [
            "DP는 비율 10에서 깨끗한 웨이퍼 2장을 보면 통과시키지만, Q-learning은 5~7장을 본 뒤에야 통과시킨다",
            "RELEASE 보상은 놓친 불량 수 x 비율이라 분산이 매우 크다. 상수 α로는 추정이 흔들리고, 확실한 INSPECT 쪽으로 기운다",
            f"비율 20·50에서 Q-learning만 비용을 낮게 본다({bias_text('qlearning', 20)}, {bias_text('qlearning', 50)}, 최대화 편향). Double Q는 {bias_text('double_q', 50)}",
        ],
        "왼쪽: 상태 (t, d)별 행동, seed 0. 오른쪽: 시작 상태에서 추정한 비용과 실제 val 비용의 차이 (음수 = 비용을 실제보다 낮게 봄).",
        split=0.5,
    )
    deep = summary.get("deep_policy_dqn", {}).get("full_inspection_by_first_pattern", {})

    def full_share(name: str) -> str:
        return f"{deep[name]['full']:.0%}" if name in deep else "-"

    wide_figure_slide(
        deck,
        "결과 6: 신경망 RL이 배운 정책 들여다보기 (DQN)",
        FIG / "fig_policy_dqn.png",
        [
            "검사 전: 과거 불량률이 낮은 제품은 바로 통과시키고, 높은 제품만 검사부터 한다",
            f"첫 웨이퍼 패턴에 따라 처리가 갈린다: Edge-Ring이면 {full_share('Edge-Ring')}가 25장 전수 검사, 정상(none)이면 {full_share('none')}만 전수 검사하고 나머지는 중간에 통과",
            "REINFORCE는 더 단순하게 '저위험 제품은 통과, 고위험 제품은 전수 검사'로 수렴했다 (비용은 비슷)",
        ],
        "왼쪽은 t=0일 때 첫 행동, 오른쪽은 첫 웨이퍼의 패턴별 로트 최종 처리다. seed 0, 비율 10, test 로트.",
        image_height=3.8,
    )
    feats = {(r["key"], float(r["ratio"])): float(r["rel_mean"]) for r in summary.get("features", [])}
    wide_figure_slide(
        deck,
        "결과 7: 확장 state 중 무엇이 효과가 있나 (REINFORCE)",
        FIG / "fig_features.png",
        [
            [
                Run("제품 정보가 이득의 대부분", bold=True),
                Run(
                    f": count+product가 비율 10에서 {pct(feats.get(('reinforce:count+product', 10.0), float('nan')))}, 전부 쓰면 {pct(feats.get(('reinforce:all', 10.0), float('nan')))}"
                ),
            ],
            f"패턴·die 불량률만 더하면 기준 DP와 거의 같다 (비율 10: {pct(feats.get(('reinforce:count+pattern', 10.0), float('nan')))}, {pct(feats.get(('reinforce:count+failrate', 10.0), float('nan')))}). Edge-Ring은 강한 신호지만 불량을 이미 찾은 뒤라 DP도 어차피 계속 검사한다",
        ],
        "같은 알고리즘에 state 구성만 바꿨다. 0보다 왼쪽이 기준 DP보다 싸다.",
        image_height=3.8,
    )

    def hp_text(key: str) -> str:
        return f"{hp[key][0]:.2f}" if key in hp else "-"

    wide_figure_slide(
        deck,
        "결과 8: 하이퍼파라미터와 웨이퍼 순서 (비용 비율 10)",
        FIG / "fig_hparams.png",
        [
            f"Double Q의 α: 0.01 → {hp_text('double_q:alpha0.01')}, 0.05 → {hp_text('double_q:alpha0.05')}, 0.2 → {hp_text('double_q:alpha0.2')} (전수 검사로 붕괴). 분산 큰 보상에는 작은 α",
            f"γ < 1은 해롭다: Q-learning γ 1 → {hp_text('qlearning:gamma1')}, 0.95 → {hp_text('qlearning:gamma0.95')}, 0.8 → {hp_text('qlearning:gamma0.8')}. 끝에 나는 escape 비용을 깎아 보기 때문",
            f"웨이퍼 순서: 무작위 {order.get('qlearning:random-last0', [float('nan')])[0]:.2f} vs waferIndex {order.get('qlearning:index-last0', [float('nan')])[0]:.2f}, 직전 결과를 state에 넣으면 {order.get('qlearning:random-last1', [float('nan')])[0]:.2f}. 교환 가능성과 일치",
        ],
        "seed 5개 평균과 95% 신뢰구간이다. DQN 학습률·Double/vanilla 차이와 엔트로피 계수 차이는 신뢰구간 안이다.",
        image_height=3.4,
    )
    vs = {(r["key"], float(r["ratio"])): (float(r["rel_mean"]), float(r["rel_ci"])) for r in summary.get("failrate_vs_dp_product", [])}
    vs_main = {(r["key"], float(r["ratio"])): (float(r["rel_mean"]), float(r["rel_ci"])) for r in summary.get("main_vs_dp_product", [])}

    def pm(table: dict[tuple[str, float], tuple[float, float]], key: str, ratio: float) -> str:
        return f"{table[(key, ratio)][0]:+.1f} ± {table[(key, ratio)][1]:.1f}%" if (key, ratio) in table else "-"

    wide_figure_slide(
        deck,
        "결과 9: 불량 기준을 die 불량률로 바꾸면 RL이 더 크게 이긴다",
        FIG / "fig_relative_failrate_compact.png",
        [
            [
                Run("REINFORCE vs 제품 위험군 DP (짝 비교)", bold=True),
                Run(f": 비율 10 {pm(vs, 'reinforce', 10.0)}, 20 {pm(vs, 'reinforce', 20.0)}, 50 {pm(vs, 'reinforce', 50.0)}"),
            ],
            f"라벨 기준에서는 차이가 없었다 (REINFORCE 비율 20 {pm(vs_main, 'reinforce', 20.0)}, DQN 비율 2 {pm(vs_main, 'dqn', 2.0)})",
            "검사한 웨이퍼의 die 불량률(연속값)이 로트 위험을 직접 알려 주는데, (t, d)나 제품 위험군 DP는 이 정보를 못 쓴다",
        ],
        "die 불량률 > 0.2 기준, 25장 로트 21,762개(라벨 없는 로트 포함). 확장 state에서 패턴은 빼고 불량률·제품만 쓴다. DQN과 A2C는 seed에 따라 흔들려 제품 위험군 DP와 유의한 차이가 없다.",
        image_height=3.9,
    )


def discussion_slides(deck: Deck) -> None:
    text_slide(
        deck,
        "토의: RL이 이기는 구간과 못 이기는 구간",
        [
            (
                "이기는 구간",
                [
                    "비용 비율 2~20: 어디서 멈출지가 성능을 가르는 구간",
                    "state에 (t, d)보다 많은 정보가 있을 때. 라벨 기준은 제품 정보, die 불량률 기준은 불량률 신호가 핵심",
                    "모델을 손으로 만들기 어려운 정보(연속 불량률)일수록 RL의 이득이 크다",
                ],
            ),
            (
                "못 이기는 구간",
                [
                    "비용 비율 50: 고립 불량을 못 잡아 전수 검사가 최적. RL은 기껏해야 같고 DQN은 가끔 더 나쁘다",
                    "같은 state의 DP 대비 표 형식 RL: 같은 정보라 이길 수 없다. α를 줄여도 비율 20에서는 MC·SARSA·Double Q가 전수 검사로 무너지고, 낙관적인 Q-learning만 버틴다",
                    "제품 정보만 쓰면 되는 라벨 기준에서는 간단한 제품 위험군 DP와 비슷하다",
                ],
            ),
            (
                "왜 그런가",
                [
                    "로트 안 불량은 강하게 몰려 있어(ICC 0.41) 몇 장으로 로트를 짐작할 수 있다",
                    "하지만 escape 비용은 드물고 크다. 이런 보상은 분산이 커서 표 형식 RL은 과검사·붕괴로, PG는 조기 수렴(비율 2에서 '전부 통과')으로 간다",
                    "고전 방법(SPRT, 튜닝 규칙)은 비율마다 튜닝하면 DP와 1~2% 차이로 강하다",
                ],
            ),
        ],
        "",
    )
    text_slide(
        deck,
        "한계와 개선 방향",
        [
            (
                "가정의 한계",
                [
                    "웨이퍼맵은 최종 전기 테스트 결과다. 실제 중간 검사는 결함 종류·검출률·비용이 다르다",
                    "검사·놓침 비용을 상수로 뒀다. 실제로는 대기 시간, 장비 가동률, 재작업 비용도 있다",
                    "HOLD가 INSPECT 반복과 비용이 같아 사실상 쓸모가 없다. 일괄 검사 할인을 넣으면 달라진다",
                ],
            ),
            (
                "실험의 한계",
                [
                    "test가 seed당 883로트라 로트 하나의 비용 변동이 커서 신뢰구간이 넓다",
                    "로트의 시간 순서가 없어 연속 로트 간 상관(같은 장비의 드리프트)은 못 썼다",
                    "제품을 die 수로만 구분했고, 제품 사전 불량률은 train 로트로 추정했다",
                ],
            ),
            (
                "개선",
                [
                    "웨이퍼맵 CNN 특징을 state에 넣기",
                    "하루 검사 장수 예산 같은 제약을 넣은 constrained RL",
                    "로트 간 상관을 쓰는 연속 의사결정, 분포 이동(새 제품) 상황 평가",
                ],
            ),
        ],
        "",
    )


def conclusion_slide(deck: Deck, summary: dict[str, Any]) -> None:
    main = cost_lookup(FIG / "table_main.csv")
    fail = cost_lookup(FIG / "table_failrate.csv")
    slide = deck.content("결론", "")
    add_paragraphs(
        slide,
        [
            [Run("WM-811K로 로트 단위 검사 샘플링 RL 환경을 만들었다", bold=True), Run(": 로트 안 불량 상관(ICC 0.41)이 강해 적응형 정책이 의미가 있다")],
            [Run("적응형이 고정 샘플링을 이긴다", bold=True), Run(f": 1·13·25번 + 보류는 기준 DP보다 비율 5에서 {pct(main[('fixed_slots:1-13-25', 5.0)][2])} 비싸다")],
            [
                Run("모델이 맞으면 DP가 최적", bold=True),
                Run(
                    f": 같은 state의 표 형식 RL은 DP를 넘지 못했다. 분산 큰 escape 보상 때문에 과검사·전수 검사 붕괴가 일어나고, α 0.01·50만 에피소드면 비율 2~10에서 DP와 1~2% 차이(MC 비율 10 {pct(main[('mc:a0.01-500k', 10.0)][2])})까지 다가간다"
                ),
            ],
            [
                Run("정보가 많으면 RL이 이긴다", bold=True),
                Run(
                    f": 신경망 RL은 (t, d)만 보는 DP보다 싸다(라벨 기준 DQN 비율 2 {pct(main[('dqn', 2.0)][2])}). 라벨 기준 이득은 제품 정보에서 와서 제품 위험군 DP와 같지만, die 불량률 기준에서는 REINFORCE가 제품 위험군 DP도 앞선다(비율 20 {pct(fail[('reinforce', 20.0)][2])} vs {pct(fail[('dp_product', 20.0)][2])})"
                ),
            ],
            [Run("불량을 놓치는 비용이 아주 크면", bold=True), Run(" 고립 불량 때문에 전수 검사가 답이다")],
        ],
        MARGIN,
        BODY_TOP,
        CONTENT_W,
        Inches(5.2),
        size=17,
        space_after=14,
    )


def build() -> Path:
    eda = load_json(EDA / "summary.json")
    summary = load_json(FIG / "summary.json") if (FIG / "summary.json").exists() else {}
    sizes = {"label": (2649, 883, 883), "failrate": (13057, 4352, 4353)}
    deck = Deck(footer="CSEG516 강화학습 텀프로젝트 · 20201612 이동주")
    title_slide(deck)
    background_slides(deck, eda)
    correlation_slides(deck, eda)
    design_slides(deck, sizes)
    hyper_slide(deck)
    setup_slide(deck)
    results_slides(deck, summary)
    discussion_slides(deck)
    conclusion_slide(deck, summary)
    related_slide(deck)
    deck.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
