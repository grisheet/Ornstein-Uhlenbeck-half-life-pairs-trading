"""Build a self-contained report from the public aggregate tables."""

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = {
    "equal": "Equal dollars",
    "ols": "Fixed regression",
    "kalman": "Fixed Kalman",
    "rolling": "Rolling Kalman",
}


def read(name):
    return pd.read_csv(ROOT / "reference" / f"{name}.csv")


def dollars(v):
    return ("−" if v < 0 else "") + f"${abs(v):,.2f}"


def chart(group):
    rows = read("years")
    y = rows[(rows.group == group) & (rows["case"] == "standard")].pivot(
        index="year", columns="method", values="total"
    )

    def line(method, color):
        nav = 10000 * np.r_[1, np.cumprod(1 + y[method])]
        points = " ".join(
            f"{72 + i * 29:.1f},{28 + (10400 - v) * 0.22:.2f}"
            for i, v in enumerate(nav)
        )
        return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>'

    grid = "".join(
        f'<path d="M72 {y}h580" stroke="#ccd6d6"/><text x="0" y="{y + 5}">${v:,}</text>'
        for y, v in [(28, 10400), (72, 10200), (116, 10000), (160, 9800), (204, 9600)]
    )
    years = "".join(
        f'<text x="{72 + 29 * i}" y="230" text-anchor="middle">{2004 + i if i else "Start"}</text>'
        for i in range(0, 21, 4)
    )
    return f'<svg viewBox="0 0 684 245" role="img" aria-label="Year-end account values for equal dollars and rolling Kalman">{grid}{years}{line("equal", "#687588")}{line("rolling", "#00776a")}</svg>'


def panel(group):
    a = read("accounts")
    q = a[a.group == group]
    base = q[q["case"] == "standard"].set_index("method")
    stress = q[q["case"] == "joint"].set_index("method")
    t = base.loc["rolling"]
    metrics = read("metrics")
    m = metrics[(metrics.group == group) & (metrics.slice == "all")].iloc[0]
    evidence = read("intervals")
    ci = evidence[(evidence.group == group) & (evidence.metric == "timing_vs_earlier")]
    lines = "".join(
        f"<tr><td>{title}</td><td>{base.loc[k, 'total']:+.2%}</td><td>{stress.loc[k, 'total']:+.2%}</td><td>{base.loc[k, 'drawdown']:.2%}</td></tr>"
        for k, title in LABELS.items()
    )
    return f"""<section id="{group}">
    <div class="stats"><div>Signals<b>{m.signals:,}</b></div><div>Trades<b>{t.trades:.0f}</b></div><div>Final balance<b>{dollars(10000 * (1 + t.total))}</b></div><div>Under stress<b>{dollars(10000 * (1 + stress.loc["rolling", "total"]))}</b></div></div>
    <article><h2>What happened to $10,000?</h2>
    <p>Year-end balances after costs. The portfolio kept the original entry and exit dates. Only the split between the two stocks changed.</p>
    <div class="key"><strong>━ Rolling Kalman</strong> &nbsp; ━ Equal dollars</div>{chart(group)}
    <table><thead><tr><th>Hedge</th><th>Total</th><th>Stress</th><th>Drawdown</th></tr></thead><tbody>{lines}</tbody></table>
    <p class="note">These are cumulative returns over 20 years. Drawdown measures the largest fall from a prior peak under normal costs.</p></article>
    <article><h2>Where the money came from</h2>
    <p>Daily gains split into two parts. One comes from the difference between the stocks’ returns. The other comes from their average return when the two positions have unequal dollar values.</p>
    <dl><dt>Difference in returns</dt><dd>{dollars(t.spread)}</dd><dt>Shared movement</dt><dd>{dollars(t.common)}</dd><dt>Trading and borrowing</dt><dd>{dollars(-t.fees - t.borrow)}</dd><dt>Net gain or loss</dt><dd>{dollars(t.total * 10000)}</dd></dl>
    <p>With equal starting dollars, the difference in returns contributed {dollars(base.loc["equal", "spread"])}. The rolling hedge earned less from this component.</p></article>
    <article><h2>Can we predict when the gap will close?</h2>
    <p>We scored {m.timing_count:,} signals with known outcomes at 5, 10 and 20 sessions. The model estimates whether the gap shrinks halfway, widens halfway or reaches neither level. Lower error is better.</p>
    <dl><dt>Historical frequencies</dt><dd>{m.frequency_loss:.4f}</dd><dt>Previous model</dt><dd>{m.earlier_loss:.4f}</dd><dt>New timing model</dt><dd>{m.hazard_loss:.4f}</dd></dl>
    <p>The estimated improvement over the previous model was {m.earlier_loss - m.hazard_loss:.4f}. The adjusted interval spans {ci.low.min():.4f} to {ci.high.max():.4f} across the two block lengths. It includes zero. The new forecasts did not control the trades above.</p></article></section>"""


def build():
    target = ROOT / "runs" / "Hedge-Study.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(
        (ROOT / "report.html.in")
        .read_text()
        .replace("<!--RESULTS-->", panel("rank") + panel("cross"))
    )
    return target


if __name__ == "__main__":
    print(build())
