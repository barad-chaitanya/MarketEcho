# MarketEcho

Finds which financial asset tends to move first, then tests with an XGBoost model whether
that signal helps predict the follower's next-day direction. SHAP shows which inputs matter.

**Stack:** Python, Streamlit, Pandas, NumPy, Plotly, statsmodels, XGBoost, SHAP, yfinance

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Method
Log returns, lagged cross-correlation, Granger causality (Bonferroni-adjusted) and Dynamic Time
Warping rank asset pairs. XGBoost then uses the leader's lagged returns to predict the follower,
trained on the first 70% of the data and tested on the last 30%.

## Limits
Predictive association is not cause and effect. Different market hours can create false leads.
Trading costs are not modelled. Model accuracy near the baseline means no real signal.
