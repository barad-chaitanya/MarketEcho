"""LeadLagLens: find which asset tends to move first."""
from itertools import permutations
import numpy as np
import pandas as pd
import streamlit as st

MISSING = []
try:
    from statsmodels.tsa.stattools import grangercausalitytests
except ImportError:
    MISSING.append("statsmodels")
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
except ImportError:
    MISSING.append("scikit-learn")


def dtw(a, b, window):
    """Average DTW distance, with warping limited to `window` steps."""
    n = len(a)
    cost = np.full((n + 1, n + 1), np.inf)
    cost[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(n, i + window) + 1):
            best = min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
            cost[i, j] = abs(a[i - 1] - b[j - 1]) + best
    return cost[n, n] / n


def analyse(prices, max_lag, roll):
    returns = np.log(prices).diff().dropna()
    z = ((returns - returns.rolling(roll).mean()) / returns.rolling(roll).std())
    z = z.replace([np.inf, -np.inf], np.nan).dropna()
    pairs = list(permutations(prices.columns, 2))
    rows = []
    for lead, follow in pairs:
        corr = {k: z[lead].shift(k).corr(z[follow]) for k in range(1, max_lag + 1)}
        lag = max(corr, key=lambda k: abs(corr[k]))
        test = grangercausalitytests(returns[[follow, lead]], maxlag=[lag])
        p = test[lag][0]["ssr_ftest"][1]
        # Bonferroni: many pairs and lags were searched
        p_adj = min(1.0, p * len(pairs) * max_lag)
        distance = dtw(z[lead].values[-500:], z[follow].values[-500:], max_lag)
        rows.append((lead, follow, lag, corr[lag], p_adj, distance))
    table = pd.DataFrame(rows, columns=["Leader", "Follower", "Lag",
                                        "Correlation", "Adjusted p", "DTW"])
    # Ranking score (a design choice, not a probability)
    table["Score"] = (table["Correlation"].abs()
                      * (1 - table["Adjusted p"]) / (1 + table["DTW"]))
    return table.sort_values("Score", ascending=False)


def ml_model(prices, lead, follow, max_lag):
    """Random Forest: can the leader's past returns predict the follower's next move?"""
    r = np.log(prices).diff().dropna()
    X = pd.DataFrame({f"{lead} lag{k}": r[lead].shift(k) for k in range(1, max_lag + 1)})
    X[f"{follow} lag1"] = r[follow].shift(1)
    d = X.assign(y=r[follow]).dropna()
    cut = int(len(d) * 0.7)  # time-ordered split, no shuffling
    train, test = d.iloc[:cut], d.iloc[cut:]
    model = RandomForestRegressor(n_estimators=200, max_depth=4,
                                  min_samples_leaf=5, random_state=0)
    model.fit(train.drop(columns="y"), train["y"])
    x_test = test.drop(columns="y")
    pred = model.predict(x_test)
    accuracy = float(np.mean(np.sign(pred) == np.sign(test["y"])))
    baseline = float(max(np.mean(test["y"] > 0), np.mean(test["y"] <= 0)))
    impact = permutation_importance(model, x_test, test["y"], n_repeats=10,
                                    random_state=0).importances_mean
    return accuracy, baseline, pd.Series(impact, index=x_test.columns)


def network(table, names):
    """Draw the lead-lag network as inline SVG (no plotting library needed)."""
    angle = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
    pos = {n: (200 + 130 * np.cos(a), 160 + 110 * np.sin(a)) for n, a in zip(names, angle)}
    svg = ['<svg viewBox="0 0 400 320" width="100%" style="max-width:560px">',
           '<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" '
           'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#e07a3f"/></marker></defs>']
    for _, r in table.iterrows():
        (x0, y0), (x1, y1) = pos[r.Leader], pos[r.Follower]
        d = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1)
        ex, ey = x1 - (x1 - x0) / d * 24, y1 - (y1 - y0) / d * 24
        svg.append(f'<line x1="{x0:.0f}" y1="{y0:.0f}" x2="{ex:.0f}" y2="{ey:.0f}" '
                   'stroke="#e07a3f" stroke-width="2" marker-end="url(#ar)"/>')
    for n, (x, y) in pos.items():
        svg.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="20" fill="#1f7a72"/>'
                   f'<text x="{x:.0f}" y="{y + 4:.0f}" font-size="11" fill="white" '
                   f'text-anchor="middle">{n[:6]}</text>')
    return "".join(svg) + "</svg>"


def heatmap(grid):
    """Correlation heatmap as a coloured HTML table."""
    rows = ["<table style='border-collapse:collapse'><tr><th></th>" +
            "".join(f"<th style='padding:6px 10px'>{c}</th>" for c in grid.columns) + "</tr>"]
    for lead in grid.index:
        cells = ""
        for fol in grid.columns:
            v = grid.loc[lead, fol]
            if pd.isna(v):
                cells += "<td style='background:#8884;padding:8px'></td>"
            else:
                rgb = "31,122,114" if v > 0 else "224,122,63"
                cells += (f"<td style='background:rgba({rgb},{min(abs(v) * 3, 1):.2f});"
                          f"padding:8px;text-align:center'>{v:.2f}</td>")
        rows.append(f"<tr><th style='padding:6px 10px'>{lead}</th>{cells}</tr>")
    return "".join(rows) + "</table>"


st.set_page_config(page_title="LeadLagLens", layout="wide")
if MISSING:
    st.error("Missing packages: " + ", ".join(MISSING) +
             ". Add them to requirements.txt (exact name, main folder), then reboot the app.")
    st.stop()
st.markdown("""<style>
.hero{background:linear-gradient(120deg,#123c4a,#1f7a72);padding:2rem;border-radius:18px;margin-bottom:1.5rem}
.hero h1{color:#fff;margin:0;padding:0}.hero p{color:#d5f2ec;margin:.4rem 0 0}
div[data-testid="stMetric"]{border:1px solid #1f7a7255;border-radius:14px;padding:1rem}
</style>
<div class="hero"><h1>LeadLagLens</h1><p>See which asset tends to move first, and which follows.</p></div>""",
            unsafe_allow_html=True)

with st.sidebar:
    source = st.radio("Data source", ["Sample data", "Yahoo Finance", "CSV upload"])
    if source == "Yahoo Finance":
        tickers = st.text_input("Tickers", "SPY, QQQ, GLD, TLT")
        period = st.selectbox("History", ["1y", "2y", "5y"], index=1)
    elif source == "CSV upload":
        file = st.file_uploader("CSV: date column, then one price column per asset")
    max_lag = st.slider("Maximum lag (days)", 1, 10, 5)
    roll = st.slider("Rolling window (days)", 10, 120, 30)
    run = st.button("Run analysis")

if not run:
    st.info("Pick a data source in the sidebar, then click Run analysis.")
else:
    if source == "Sample data":
        rng = np.random.default_rng(1)
        a = rng.normal(0, 0.01, 500)
        b = 0.7 * np.roll(a, 2) + rng.normal(0, 0.006, 500)
        c = rng.normal(0, 0.01, 500)
        prices = pd.DataFrame(100 * np.exp(np.cumsum(np.c_[a, b, c], axis=0)),
                              columns=["A", "B", "C"],
                              index=pd.bdate_range("2024-01-01", periods=500))
        st.caption("Demo on synthetic data: B is built to follow A by 2 days.")
    elif source == "Yahoo Finance":
        symbols = [t.strip().upper() for t in tickers.split(",") if t.strip()]
        try:
            import yfinance as yf
        except ImportError:
            st.error("yfinance is missing. Add it to requirements.txt.")
            st.stop()
        prices = yf.download(symbols, period=period, auto_adjust=True)["Close"]
    elif file:
        prices = pd.read_csv(file, index_col=0, parse_dates=True).sort_index()
    else:
        st.error("Upload a CSV file first.")
        st.stop()
    prices = pd.DataFrame(prices).dropna(axis=1, how="all").dropna()
    if prices.shape[1] < 2 or len(prices) < roll + 100 or (prices <= 0).any().any():
        st.error("Need at least 2 assets with positive prices and enough history.")
        st.stop()
    table = analyse(prices, max_lag, roll)
    top = table.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Top-ranked pair", f"{top.Leader} → {top.Follower}")
    c2.metric("Lag (days)", int(top.Lag))
    c3.metric("Correlation", f"{top.Correlation:.2f}")
    if top["Adjusted p"] >= 0.05:
        st.warning("The top pair is not statistically significant.")
    st.subheader("Ranked pairs")
    st.dataframe(table, hide_index=True)
    st.subheader("Correlation heatmap (row leads column)")
    grid = table.pivot(index="Leader", columns="Follower", values="Correlation")
    st.markdown(heatmap(grid), unsafe_allow_html=True)
    st.subheader("Lead-lag network")
    strong = table[table["Adjusted p"] < 0.05]
    if strong.empty:
        st.info("No pair passed the adjusted 5% significance test.")
    else:
        st.markdown(network(strong, list(prices.columns)), unsafe_allow_html=True)

    st.subheader("Machine learning check (Random Forest + permutation importance)")
    st.write("Trained on the first 70% of the history and tested on the last 30%. "
             "A model only adds value if it beats the baseline.")
    results, shap_top = [], None
    with st.spinner("Training models..."):
        for _, row in table.head(3).iterrows():
            acc, base, impact = ml_model(prices, row.Leader, row.Follower, max_lag)
            results.append({"Pair": f"{row.Leader} → {row.Follower}",
                            "Model accuracy": f"{acc:.1%}",
                            "Baseline": f"{base:.1%}",
                            "Beats baseline": "Yes" if acc > base else "No"})
            if shap_top is None:
                shap_top = (f"{row.Leader} → {row.Follower}", impact)
    st.dataframe(pd.DataFrame(results), hide_index=True)
    st.subheader(f"What drives the prediction? ({shap_top[0]})")
    imp = shap_top[1].sort_values()
    st.bar_chart(imp, horizontal=True, color="#1f7a72")
    st.caption("Longer bars mean that shuffling that input hurts the model more, so it matters more.")
