"""Build the ten-page technical paper from frozen public tables with Open Sans and ReportLab."""

from pathlib import Path
import json
import os
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit

R = Path(__file__).resolve().parents[1]
REF = R / "fieldwork/reference"
DATA = json.loads((REF / "brief.json").read_text())
FONT = Path(os.getenv("OPEN_SANS_DIR", "/usr/share/fonts/truetype/open-sans"))
for face, file in [("reg", "Regular"), ("bold", "Bold"), ("semi", "Semibold")]:
    pdfmetrics.registerFont(TTFont(face, str(FONT / f"OpenSans-{file}.ttf")))
W, H = 612, 792
L, T = 48, 564
A = "#006C65"
B = "#AA4A23"
INK = "#132938"
MID = "#405968"
LIGHT = "#D2DFE0"
PALE = "#EDF5F3"
c = Canvas(str(R / "reports/Research-Release.pdf"), pagesize=(W, H), invariant=1)
c.setTitle("Does half-life predict a trade? | OU research 1.0")
c.setAuthor("OU Research • grisheet")
c.setSubject(
    "Market-neutral pairs, statistical inference, cash opportunity cost and execution"
)
page = 0
y = 0
repo = "https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading"
url = repo + "/tree/v1.0.0/research/"


def text(x, top, s, size=11, face="reg", color=INK, right=False):
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    w = pdfmetrics.stringWidth(s, face, size)
    if (x - w if right else x) < 22 or (x if right else x + w) > 593:
        raise ValueError((page, s, w))
    (c.drawRightString if right else c.drawString)(x, H - top, s)


def line(x, a, z, b, color=LIGHT, width=0.7):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, H - a, z, H - b)


def box(x, top, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - top - h, w, h, stroke=0, fill=1)


def link(x, t, title, href):
    text(x, t, title, 10, "semi", A)
    c.linkURL(
        href,
        (x, H - t - 3, x + pdfmetrics.stringWidth(title, "semi", 10), H - t + 10),
        relative=0,
        thickness=0,
    )


def begin(label, title, subtitle):
    global page, y
    if page:
        end()
    page += 1
    c.bookmarkPage(str(page))
    c.addOutlineEntry(title, str(page))
    box(L, 36, 11, 11, A)
    text(68, 46, "OU RESEARCH    /    1.0", 9, "bold", INK)
    text(T, 46, label.upper(), 9, "semi", MID, True)
    line(L, 59, T, 59)
    text(L, 104, title, 26.3, "bold")
    y = 132
    para(subtitle, 12.5, 18, MID)
    y += 6


def end():
    print("Page", page, "bottom", y)
    if y > 744:
        raise ValueError("Page overflow")
    line(L, 748, T, 748)
    text(L, 766, "QUANTITATIVE RESEARCH     /     DECEMBER 2026", 8.3, "semi", MID)
    text(T, 766, f"{page:02d}   /   10", 9, "bold", A, True)
    c.showPage()


def para(s, size=11, step=16, color=INK):
    global y
    for row in simpleSplit(s, "reg", size, T - L - 1):
        text(L, y, row, size, "reg", color)
        y += step
    y += 9


def h(s):
    global y
    y += 6
    text(L, y, s, 14, "bold")
    y += 22


def callout(title, body):
    global y
    lines = simpleSplit(body, "reg", 10.8, 477)
    bh = 44 + len(lines) * 15
    box(L, y - 9, T - L, bh, PALE)
    box(L, y - 9, 3, bh, A)
    text(L + 15, y + 11, title, 11.5, "bold", A)
    for i, row in enumerate(lines):
        text(L + 15, y + 31 + 15 * i, row, 10.8)
    y += bh + 13


def table(head, rows, cols=(401, 554), rowheight=25, size=10.4):
    global y
    for i, row in enumerate([head, *rows]):
        if not i:
            box(L, y - 14, T - L, rowheight, INK)
        elif i % 2:
            box(L, y - 14, T - L, rowheight, "#F1F5F6")
        for j, s in enumerate(row):
            face = "semi" if i == 0 or j == 0 else "reg"
            text(
                L + 10 if not j else cols[j - 1],
                y + 1,
                s,
                size if i else 9.5,
                face,
                "#FFFFFF" if not i else INK,
                bool(j),
            )
        y += rowheight
    y += 13


def pct(x):
    return f"{x * 100:+.2f}%".replace("-", "−")


def get(group, case):
    return next(
        a
        for a in DATA["books"]
        if a["group"] == group and a["policy"] == "candidate" and a["case"] == case
    )


def chart(group):
    global y
    left = 95

    def x(i):
        return left + 460 * i / 20

    def yt(v):
        return y + (1.08 - v) * 1450

    for k in range(-2, 9, 2):
        v = 1 + k / 100
        line(left, yt(v), 555, yt(v), MID if k == 0 else LIGHT)
        text(88, yt(v) + 3, f"${100 + k}k", 9, "reg", MID, True)
    for i in [0, 5, 10, 15, 20]:
        text(
            x(i) - 12, yt(0.98) + 16, "Start" if not i else str(2004 + i), 9, "reg", MID
        )
    for case, col in [("normal", A), ("joint", B)]:
        v = 1.0
        for i, r in enumerate(get(group, case)["years"]):
            value = v * (1 + r)
            if case == "joint":
                c.setDash([4, 2])
            line(x(i), yt(v), x(i + 1), yt(value), col, 2)
            c.setDash()
            v = value
        c.setFillColor(HexColor(col))
        c.circle(x(20), H - yt(v), 3, stroke=0, fill=1)
    y += 188


begin(
    "01   /   Abstract",
    "Does half-life predict a trade?",
    "An empirical study of US equity pairs, convergence forecasts and the cost of turning a signal into a position.",
)
para(
    "The model estimates how fast two stocks might move back together after their prices diverge. We tested whether that estimate identifies trades that earn enough to cover costs. A strategy that also uses market conditions earned a small simulated gain in two portfolios. Neither portfolio established reliable profitability."
)
h("Rank 2,100 portfolio   /   Growth of $100,000")
text(L, y, "Base costs     +6.52%", 10.5, "bold", A)
text(215, y, "Delay and double costs     +1.54%", 10.5, "bold", B)
y += 18
chart("bridge")
para(
    "Year-end balances, 2005–2024. Uninvested cash earns zero in this comparison. The solid line shows base costs and the dashed line shows stress. Balances hide changes within each year.",
    9.4,
    13,
    MID,
)
para(
    "The base result compounds to 0.32% per year. A second portfolio returned 2.20% in total and lost 0.69% under stress. All 28 adjusted intervals included zero. Omitting 2008 and 2020 from both fitting and trading left stressed losses in both accounts."
)
callout(
    "Release decision   /   Research only",
    "Freeze the strategy and preserve the original paper decisions. Require new observations and external review before considering any change. No capital is authorized. This paper is not financial advice.",
)

begin(
    "02   /   Research history",
    "From four trades to two portfolios",
    "Each experiment addressed a different question. Most repeated earlier historical periods, so their results cannot be counted as independent confirmations.",
)
h("The starting experiment")
para(
    "Using daily adjusted prices from January 2015 to December 2026, the original project screened preselected pairs in a formation sample and traded the remaining dates. PEP/PG and KO/PEP passed. The half-life rule lost 3.82% across four trades, versus an 8.00% loss at fixed size. With both pairs sharing a stock, the experiment offered very little independent evidence."
)
h("How the research changed")
table(
    ["Study", "Question", "Main finding"],
    [
        ["01", "Does a longer sample help?", "56 trades across 38 years at +2.45%"],
        ["02", "When does a gap narrow?", "Mid-cap account lost 4.72%"],
        ["03", "Can a profit filter help?", "149 trades at −3.97%"],
        ["04", "Does a target beat a stop?", "294 trades at −1.90%"],
        ["05", "Hold or exit after review?", "157 trades at −2.12%"],
        ["06–07", "Hedge or enter sooner?", "No robust improvement"],
        ["08–09", "Do gains transfer?", "Timing and cheap stocks mattered"],
        ["10", "Predict the full four days?", "Both groups lost under stress"],
        ["11–13", "Can conditions help?", "Gains diverged under stress"],
    ],
    (317, 553),
    24,
    10,
)
para(
    "The original rule varied size, stops and holding period with half-life. The later four-session experiment uses a new entry screen and a fixed horizon. Its results cannot be attributed to the original sizing rule. Early mid-cap figures in this table cover 2005–2024."
)
link(L, y, "Open the full study index and earlier technical reports", url + "README.md")
y += 18

begin(
    "03   /   Statistical model",
    "What half-life measures",
    "A forecast for the average remaining gap is different from a prediction of the day a particular trade will hit its target.",
)
h("Estimate the speed of mean reversion")
para(
    "Let X be the cumulative difference in daily log total returns of a pair. On 252 sessions ending at the signal close, regress each change on a constant and the preceding level. Write the fitted relation as ΔX = a − θX + ε. We use the daily Euler approximation, with μ = a/θ and residual standard deviation σ. The resulting half-life is ln(2)/θ for positive θ."
)
callout(
    "The amount expected during the actual holding period",
    "Orient the pair so g = μ − X is positive at the signal. With entry one session later and exit five sessions later, the OU forecast for held log movement is g × [exp(−θ) − exp(−5θ)]. The first session is excluded.",
)
h("Where the raw prediction missed")
table(
    ["Standard window, 2005–2024", "Rank 2,100", "Combined"],
    [
        ["Complete moves / all signals", "1,316 / 1,319", "2,172 / 2,173"],
        ["Predicted before entry", "+0.85%", "+0.56%"],
        ["Observed before entry", "+0.13%", "+0.12%"],
        ["Predicted during holding", "+2.90%", "+1.95%"],
        ["Observed during holding", "+0.49%", "+0.23%"],
        ["Squared error vs zero change", "+12.88%", "+17.98%"],
    ],
)
para(
    "These are log spread changes before costs across all complete signals, including rejections. The raw forecast was too large. A discrete autoregressive calculation produced the same qualitative result. A multiplier fitted to older data reduced errors versus zero change by just 0.58% and 0.36% respectively, with substantial uncertainty."
)
link(L, y, "Study 10   /   Calibration and held returns", url + "horizon/README.md")
y += 17

begin(
    "04   /   Data and timing",
    "What was known at each close?",
    "The main test uses historical market-value ranks. A separate small-cap check uses holdings disclosed by an exchange-traded fund.",
)
h("Form the universe before the quarter starts")
para(
    "At the last close of the preceding quarter, rank common shares on the three major US exchanges by market value. Keep distinct security IDs. The first account pairs ranks 1,701–2,100 with 2,101–2,500. The combined account shares capital across two pools, ranks 101–900 and 901–1,700, pairing across each midpoint. The accounts overlap in calendar time."
)
para(
    "Require 252 valid prior returns, positive price codes on at least 95% of those sessions and a final price of at least $5. Rank potential pairs by the weaker correlation in two 126-session halves. Require at least 0.35 in each, a slope between 0.5 and 2, and daily spread volatility of at least 0.2%. Select up to 80 disjoint pairs per pool."
)
h("Detect an unusually wide gap")
para(
    "The absolute standardized deviation must cross from below 2 to above 2 and stay below 3.5. Use σ divided by the square root of 2θ as the stationary scale. Require a half-life from 2 to 60 sessions. Wait 22 sessions between signals for that pair within a quarter. The primary window requires at least 22 sessions left. Later signals with 6–21 sessions remain separate."
)
h("Check the archive")
table(
    ["Evaluation coverage", "Count", "Interpretation"],
    [
        ["Stock-quarter memberships", "528,000", "Before eligibility filters"],
        ["Eligible records", "405,499", "Formation history available"],
        ["Early ends among eligible", "5,775", "Follow-up needed"],
        ["Post-signal leg-days", "96,048", "8,004 × 2 legs × 6 days"],
        ["Irregular observations", "49", "24 midpoints, 25 gaps"],
    ],
    (317, 554),
    24,
    10,
)
para(
    "Of the 25 gaps, 24 occurred after the last archived price on six legs. A final missing price cannot identify the reason or the payout. An additional 259 discrepancies above 1% between prices and total returns may reflect corporate actions. These flags were used for diagnosis only.",
    10,
    14,
    MID,
)

begin(
    "05   /   Estimation",
    "Two predictions at the signal close",
    "A trade can move in the expected direction and still lose money after costs. Separate models estimate the size of the move and the net payoff.",
)
h("Build the information set")
para(
    "Thirteen baseline inputs summarize distance, standardized deviation, estimated speed, spread risk, the latest jump, five-day direction, common return, correlation, correlation change, relative volatility, market stress, beta difference and shift in hedge slope. The 22-input challenger also includes the raw OU forecast, two indicators and six interactions."
)
para(
    "Market turbulence starts when the latest 21-session market volatility reaches 1.5 times earlier volatility. Instability means correlation fell by at least 0.25 or the absolute standardized slope shift exceeds 3. Each flag interacts with the raw prediction, jump and spread risk."
)
h("Refit once a year")
para(
    "Use eligible training signals from ranks 501–900 in the preceding 15 years. The maturity date at T+22 must precede the fifth-to-last trading date before the forecast year. This enforces a gap between fitting and prediction. Require at least 250 records. The first eligible year was 1989. For later use the 2025 fit is frozen through 2027."
)
para(
    "Give each observation weight proportional to one over the square root of that date’s signal count. Normalize the weights to sum to one. Standardize features, clip at five standard deviations, and minimize weighted squared error plus 0.5 times the sum of squared slopes. The intercept is unpenalized. Training responses are clipped to ±10%."
)
h("Score all eligible opportunities")
para(
    "The payoff target uses equal dollars per leg, four held returns and normal charges. A canceled entry yields zero. The movement model trains on half the complete signed log change, then doubles its prediction. Only positive predicted net payoffs proceed to portfolio sizing. Forecast accuracy includes rejected opportunities."
)
callout(
    "Why the evidence remains exploratory",
    "Ranks, dates and the choice of a four-day holding period reflect earlier work. Annual chronological refitting protects the date boundary but does not create a new historical holdout.",
)

begin(
    "06   /   Portfolio results",
    "How much reached the account?",
    "The headline figures are simulated cumulative returns over 5,033 sessions. Each account starts with $100,000. Base charges apply to both sides of every position.",
)
h("One trading calendar, separate capital limits")
para(
    "At T, size whole shares for the next close. Reserve pending orders and prevent shared names. Allow ten open or pending pairs, gross exposure up to 50% of equity and at most 5% per pair. Limit estimated daily pair risk to 0.1% of equity. Require imbalance no greater than 1% of pair gross. At sizing, check every subset of existing positions against 0.5% net and 1% beta limits. Prices and exposures can drift before and after execution."
)
table(
    ["Original signal window", "Rank 2,100", "Combined"],
    [
        ["One-day screen, four days held", "+2.58%", "+0.68%"],
        ["Earlier four-day screen", "+3.52%", "+2.31%"],
        ["New screen, completed trades", "296", "179"],
        ["New screen, rejected by sizing or limits", "66", "57"],
        ["Winning trades", "162", "99"],
        ["Average gross exposure", "0.93%", "0.59%"],
        ["Worst daily drawdown", "−1.55%", "−1.21%"],
        ["Base compound annual return", "+0.32%", "+0.11%"],
        *[
            [s, pct(get("bridge", k)["total"]), pct(get("combined", k)["total"])]
            for k, s in [
                ("normal", "Base total"),
                ("late", "Delay only"),
                ("double", "Double costs only"),
                ("joint", "Delay and double costs"),
                ("friction", "High fees and borrowing"),
            ]
        ],
    ],
    rowheight=23,
)
para(
    "Base entry is T+1 and exit T+5. Charge 10 basis points per dollar traded and 2% annual borrow on the previous short value, divided by 252. Stress moves both fills one session later and doubles both rates. The high-fee case uses original timing, 25 basis points, $1 per leg per order and 10% borrowing. Recalculate position sizes under each case.",
    10.4,
    15,
)
para(
    "The 30% adverse convention for a missing held leg does not bound the possible loss on a short. No primary challenger trade had an interrupted holding path.",
    10,
    14,
    MID,
)

begin(
    "07   /   Statistical evidence",
    "How uncertain are the estimates?",
    "All 28 adjusted intervals include zero. The data are compatible with both gains and losses. Failure to establish a reliable gain does not prove the true effect is zero.",
)
h("Annualized estimates with simultaneous ranges")
rows = []
for k, group in [("bridge", "Rank 2,100"), ("combined", "Combined")]:
    for a in DATA["intervals"]:
        if a["group"] == k and a["endpoint"] in ["annual", "stress", "matched"]:
            measure = {"annual": "Base", "stress": "Stress", "matched": "Matched"}[
                a["endpoint"]
            ]
            rows.append(
                [
                    group,
                    measure,
                    str(a["block"]),
                    pct(a["estimate"]),
                    pct(a["lower"]),
                    pct(a["upper"]),
                ]
            )
table(
    ["Group", "Test", "Quarters", "Estimate", "Low", "High"],
    rows,
    (211, 292, 380, 466, 554),
    21.7,
    10.1,
)
para(
    "The estimate is the sum of daily returns divided by 20. Matched is the advantage over the earlier four-day rule after matching average gross exposure inside each draw. This is a statistical comparison. The account results on page 6 compound daily returns.",
    10,
    14,
    MID,
)
h("Paired resampling")
para(
    "Keep all 80 quarters, including idle periods. Draw 50,000 circular block samples at each of two lengths, four and eight quarters. Use the same sampled quarters across groups and methods. Two-sided percentile bounds allocate 5% total error across 28 tests using Bonferroni adjustment. The adjustment covers this family only."
)
para(
    "Four other questions compare squared forecast errors. The new model lowered net error by 0.00000828 at rank 2,100 and raised it by 0.00000075 combined. Held movement error was lower on average than adjusted OU, the prior mean and zero. None of these improvements met the decision threshold.",
    10.5,
    15,
)
link(
    L, y, "View all 28 estimates and bounds", url + "fieldwork/reference/intervals.csv"
)
y += 15

begin(
    "08   /   Robustness",
    "How much depends on crisis years?",
    "A handful of important dates, assumptions about missing observations and the return on uninvested cash change the economic interpretation.",
)
h("Omit the same years from training and trading")
table(
    ["Scenario", "Rank 2,100", "Combined"],
    [
        ["Base, all years", "+6.52%", "+2.20%"],
        ["Base, omit 2008 and 2020", "+2.44%", "+0.65%"],
        ["Stress, all years", "+1.54%", "−0.69%"],
        ["Stress, omit 2008 and 2020", "−1.86%", "−1.60%"],
    ],
)
para(
    "The exclusions remove signals dated in those years. They retain later features computed from actual price histories. Dropping just 2008’s realized return without refitting leaves −0.47% under stress at rank 2,100. Relearning without its signals and skipping its trades leaves −1.13%. These diagnostics followed the original results."
)
h("Changing five training payoffs")
para(
    "Six training paths were incomplete. One prevented entry. Treating the other five as flat instead of applying an adverse shock changed 41 screen decisions. The combined stress loss rose from 0.69% to 2.08%. Delisting proceeds and security changes need independent reconciliation."
)
h("Account for interest on idle cash")
para(
    "The Kenneth French daily risk-free proxy earned 36.61% over the test. Crediting that rate to capital outside the previous close’s gross exposure raises base returns to 45.19% and 39.43%. Under stress the accounts end at 38.40% and 35.50%. The first loses its lead if annual cash interest falls 6.56 basis points below the reference. This holds trading weights fixed."
)
para(
    "Separately, regress daily excess returns on the five Fama–French factors, momentum and short-term reversal. Use Newey–West errors with five and 22 lags. Annualized base intercepts were +0.29% and +0.07%. All eight adjusted intervals covered zero. These checks are outside the primary family.",
    10.5,
    15,
)
link(L, y, "Cash assumptions and risk regressions", url + "fieldwork/CASH.md")
y += 16

begin(
    "09   /   Trading conditions",
    "Would the prices be available?",
    "A separate test on small-cap holdings from January 2025 to December 23, 2026 illustrates how costs can overwhelm a thin edge.",
)
para(
    "We matched 4,032 of 4,836 repeated holding records from eight quarterly snapshots of the iShares Core S&P Small-Cap ETF (IJR). Two consecutive filings had to be public before the trading quarter. Some securities lacked usable price histories. The 2025 model was fixed. The new screen produced 11 completed standard-window trades from 118 signals."
)
h("From simulated profit to estimated loss")
y += 4
for label, amt in [
    ("Before charges", 334),
    ("Base net", 221),
    ("Spread estimate", -589),
    ("Impact estimate", -18),
    ("Borrow estimate", -8),
    ("Revised net", -281),
]:
    top = y
    text(L, y + 5, label, 10, "semi")
    box(
        385 + min(0, amt * 0.33),
        top - 5,
        max(1, abs(amt) * 0.33),
        11,
        A if amt > 0 else B,
    )
    line(385, top - 8, 385, top + 10, MID)
    text(
        T,
        y + 5,
        ("−" if amt < 0 else "+") + f"${abs(amt)}",
        10.5,
        "bold",
        A if amt > 0 else B,
        True,
    )
    y += 23
y += 8
para(
    "The two net rows are alternative cost treatments on $100,000. Estimated spread, impact and borrowing replace the base charges. Values are rounded to dollars.",
    9.7,
    14,
    MID,
)
h("Liquidity and borrowing")
para(
    "For each leg use a 20-session trailing high-low spread estimate ending before the signal. Charge the greater of half that spread or 10 basis points, plus half the daily volatility times the square root of volume participation. Cap each leg at 1% of average daily dollar volume. With no recycling of unused funds, 59% of desired dollars fit at $10 million and 14% at $100 million."
)
para(
    "The fund disclosed some lending for 30 of the 151 short selections across both windows. That cannot establish available quantity, actual loan fees or recall risk. The test has no synchronized order book and does not measure actual execution. Its small sample and incomplete coverage preclude a reliable capacity estimate."
)
link(
    L, y, "Filing dates and SEC source records", url + "fieldwork/reference/filings.csv"
)
y += 16

begin(
    "10   /   Review and sources",
    "Where development stops",
    "Version 1.0 freezes the model and its evidence. A successful replication establishes consistency of the calculations. The historical trading case remains unproven.",
)
h("What was checked")
para(
    "A second implementation rebuilt trading targets and estimated the models with a different numerical solver. It enumerated balanced share quantities, reconstructed portfolio returns and resampled quarter frequencies. All six account comparisons, 160 quarter records and 28 intervals matched. Raw signal histories reproduced 16 inputs on 14,380 records through the close."
)
para(
    "The 252-session replay of 2024 recovered 55 forecasts and outcomes. All 275 required quote observations were absent. An isolated synthetic run tests the accounting when quotes are present. These are internal checks using the same source histories. An unaffiliated review and an untouched forward record are outstanding."
)
h("Requirements for the next decision")
para(
    "Keep the existing scanner unchanged and observe the challenger separately. Require every scheduled 2027 close, no missed signals or pending outcomes, complete primary movements and quotes, at least 30 priced positive forecasts, lower error on all four comparisons and a positive average lot after additional fees and borrow. Even passing warrants only independent review."
)
callout(
    "What would justify reopening the model?",
    "New prospective evidence, verified payouts or loan data, or a reproducible defect. Record any change as a new version. Never overwrite a failed observation. No broker or live collection is active.",
)
h("Source notes and reproducibility")
para(
    "The third-party archive spans 1968–2024. Original and IJR price data came from Yahoo Finance. Fund reports come from SEC N-PORT filings. Market factors come from Kenneth French’s Data Library. The spread approximation follows Corwin and Schultz (2012), Journal of Finance 67, 719–760.",
    9.9,
    14,
    MID,
)
link(L, y, "Code and audit record", url + "release")
link(
    205,
    y,
    "Stock archive",
    "https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24",
)
link(310, y, "Factors and source URLs", url + "fieldwork/reference/factors_sources.csv")
link(475, y, "Paper rules", url + "fieldwork/FORWARD.md")
y += 15
end()
c.save()
