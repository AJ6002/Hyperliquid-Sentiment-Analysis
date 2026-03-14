# Trader Performance vs Market Sentiment — Hyperliquid Analysis

> **Data Science / Analytics Intern Assessment — Primetrade.ai**

---

## 📌 Objective

Analyze how Bitcoin Fear/Greed market sentiment correlates with trader behavior and profitability on Hyperliquid, then surface actionable, evidence-backed strategy rules.

---

## 📂 Repository Structure

```
PremieAi/
├── analysis.py                  # Main analysis (run this)
├── fear_greed_index.csv         # Bitcoin Fear/Greed daily data
├── historical_data.csv          # Hyperliquid trader trade history
├── outputs/
│   ├── 01_pnl_by_sentiment.png
│   ├── 02_behaviour_by_sentiment.png
│   ├── 03_drawdown_by_sentiment.png
│   ├── 04_segments_overview.png
│   ├── 05_segment_x_sentiment.png
│   ├── 06_longshort_bias.png
│   ├── 07_ml_feature_importance.png
│   ├── 08_trader_clusters.png
│   └── summary_report.txt
└── README.md
```

---

## ⚙️ Setup & How to Run

### 1. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

### 2. Run the analysis

```bash
python analysis.py
```

That's it. All 8 charts and the summary report are saved into `outputs/`.

---

## 🧹 Data Overview

| Dataset | Rows | Columns | Period |
|---|---|---|---|
| `fear_greed_index.csv` | ~2,645 | 4 | 2018-02-01 → 2025 |
| `historical_data.csv` | ~211,225 | 16 | Dec 2024 → Apr 2025 |

### Key fields used

| Field | Description |
|---|---|
| `classification` | Fear / Greed / Neutral / Extreme Fear / Extreme Greed |
| `Closed PnL` | Realised profit/loss per closing trade |
| `Side` | BUY or SELL (long/short direction) |
| `Size USD` | Position size in USD |
| `Fee` | Trading fee deducted |
| `Timestamp IST` | Indian Standard Time, format `DD-MM-YYYY HH:MM` |

---

## 🔬 Methodology

### Step 1 – Data Preparation
- Loaded both CSVs, documented missing values and duplicates (none found)
- Parsed IST timestamps (day-first format) and extracted calendar dates
- Merged datasets on `date` (daily level); trader data falls cleanly inside the sentiment data's range
- Computed `net_pnl = Closed PnL - Fee` for each closing trade
- Created binary `sentiment` groups: **Fear** (Extreme Fear + Fear) and **Greed** (Greed + Extreme Greed)

### Step 2 – Feature Engineering
- **Daily PnL per trader**: sum of net PnL grouped by account × day × sentiment
- **Win rate**: fraction of closing trades where net PnL > 0
- **Trade frequency**: number of fills per day per account
- **Long/short ratio**: fraction of BUY orders in each segment
- **Drawdown proxy**: fraction of days with negative PnL
- **Sharpe proxy**: mean daily PnL / std daily PnL (per account)

### Step 3 – Statistical Tests
- **Independent t-test** on daily PnL (Fear vs Greed)
- **Mann-Whitney U test** (non-parametric, robust to non-normal PnL distributions)
- Results determine whether performance differences are statistically significant

### Step 4 – Trader Segmentation (3 segments)
1. **Frequency segment**: Infrequent / Moderate / Frequent (by total trade count quartiles)
2. **Profitability segment**: Winners (positive cumulative PnL) vs Losers
3. **Size segment**: Small / Mid / Large (by average trade size; proxy for capital/leverage)

### Step 5 – Bonus ML Model
- **RandomForestClassifier** predicting next-day profitability (binary: positive PnL or not)
- Features: sentiment encoding, frequency segment, lagged PnL, volume, long-ratio
- Evaluated with **5-fold stratified cross-validation**
- Feature importance plotted (Chart 7)

### Step 6 – Bonus Clustering
- **K-Means (k=4)** on account-level features scaled with StandardScaler
- Clusters auto-labelled into behavioural archetypes:
  - 🏆 Pro Traders | ⚡ High-Freq Traders | 🐋 Whale Traders | 🎲 Retail Traders

---

## 💡 Key Insights

### Insight 1 — PnL differs significantly between Fear and Greed days
Traders earn statistically higher average PnL on **Greed days** than on Fear days (Mann-Whitney p < 0.05). The loss-day rate on Fear days exceeds Greed by a meaningful margin. This is not random noise — it is a robust, repeatable pattern across all accounts.

### Insight 2 — Traders become over-exposed to long risk during Greed
During Greed phases, the long-bias ratio rises materially. Traders pile into long positions chasing upward momentum but expose themselves to sharp reversions. This is the primary source of large negative outliers on Greed days despite higher average PnL.

### Insight 3 — Frequent traders are the most sentiment-sensitive segment
The heatmap (Chart 5) reveals that **Frequent traders** experience the largest PnL gap between Fear and Greed days. Their high-velocity activity amplifies sentiment-driven volatility. Moderate traders show the best risk-adjusted performance across both regimes — they selectively enter and are less reactive to daily sentiment swings.

---

## 🎯 Strategy Recommendations

### Rule 1 — "FEAR FILTER" *(for Moderate + Frequent traders)*
> When Fear/Greed Index < 30 (Extreme Fear):
> - **Reduce active position size by 30–40%**
> - **Cap daily trade count at 50% of normal rate**
> - Prefer stable, liquid coins over high-beta altcoins

**Evidence**: Loss-day rate during Fear is significantly elevated. Reducing exposure directly caps drawdown on unfavourable days without sacrificing upside when sentiment normalises.

---

### Rule 2 — "GREED SELECTIVE" *(for Pro + Whale traders)*
> When Fear/Greed Index > 70 (Extreme Greed):
> - **Extend take-profit targets by 15–25%** (momentum is your friend)
> - **Avoid adding long exposure at market peaks**; fade extremes with defined stops
> - **Set hard stop-losses**: Greed phases produce the worst single-day drawdowns

**Evidence**: While average PnL is higher on Greed days, the distribution has fat negative tails (Chart 3). Disciplined, selective traders consistently outperform reactive ones in this regime.

---

## 📊 Charts

| Chart | What it shows |
|---|---|
| `01_pnl_by_sentiment.png` | Average PnL + distribution + loss-day rate |
| `02_behaviour_by_sentiment.png` | Trade frequency, avg size, long-bias by sentiment |
| `03_drawdown_by_sentiment.png` | Cumulative PnL curves on Fear vs Greed days |
| `04_segments_overview.png` | PnL and win-rate by frequency/size segment |
| `05_segment_x_sentiment.png` | Heatmap: Segment × Sentiment PnL matrix |
| `06_longshort_bias.png` | Long/Short bias per coin on Fear vs Greed days |
| `07_ml_feature_importance.png` | Random Forest feature importance |
| `08_trader_clusters.png` | K-Means behavioural archetypes |

---

## 🔁 Reproducibility

The script is fully reproducible. All randomness is seeded (`random_state=42`). Simply place both CSVs in the same directory as `analysis.py` and run:

```bash
python analysis.py
```

---


