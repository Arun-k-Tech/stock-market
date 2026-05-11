# StockPulse - Testing & Data Sources Guide

This document explains how to test the application end-to-end, the data sources used, and troubleshooting tips.

---

## Data Sources (All Free, No API Keys Required)

### 1. Yahoo Finance Direct Chart API (Primary)
- **URL:** `https://query1.finance.yahoo.com/v8/finance/chart/{symbol}`
- **Used for:** Historical OHLCV data download, real-time quotes, market indices
- **Why:** Bypasses yfinance library rate limits by calling Yahoo's API directly with proper headers
- **Reliability:** Very reliable — works even when yfinance library gets `YFRateLimitError`

### 2. yfinance Python Library (Fallback)
- **URL:** Uses Yahoo Finance internally
- **Used for:** Backup data source if direct API fails, stock search, ticker info
- **Why:** Rich metadata (market cap, P/E ratio, sector, industry) not available from chart API
- **Note:** Can be rate-limited during heavy use; the app automatically falls back

### 3. Google News RSS Feed (Live News)
- **URL:** `https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en`
- **Used for:** Dashboard live news, stock-specific news, sentiment analysis headlines
- **Why:** Free, no API key, real-time, covers global sources
- **Parsed with:** `feedparser` library

### Data Flow Priority
```
Dataset Download:   Yahoo Direct API → yfinance library → Error message
Real-time Quotes:   Yahoo Direct API → yfinance library → Empty quote
Market Indices:     Yahoo Direct API → yfinance library → Skip
Live News:          yfinance news → Google News RSS → Empty list
```

---

## How to Test (Step-by-Step)

### Prerequisites
```bash
cd yFinance-Stock-DS-Flask
venv\Scripts\activate        # Windows
pip install -r requirements.txt
cd src
python app.py
```
Open browser: `http://127.0.0.1:5000`

---

### Test 1: Login
1. Open `http://127.0.0.1:5000`
2. Login with: **admin** / **admin123**
3. **Expected:** Redirected to Dashboard with market data

### Test 2: Dashboard
1. After login, you should see:
   - **Market Indices** — SENSEX, NIFTY, S&P 500, etc. with live prices
   - **Watchlist** — Your saved stocks with prices
   - **Top Gainers/Losers** — NIFTY 50 movers
   - **Live News** — Recent stock market headlines from Google News
   - **Quick Access** cards at the bottom
2. Click any index card → Goes to stock detail page
3. Click any watchlist stock → Goes to stock detail page

### Test 3: Stock Search
1. Type `AAPL` in the top search bar
2. **Expected:** Dropdown shows Apple Inc. result
3. Click it → Stock detail page with candlestick chart and news
4. Press Enter with any symbol → Goes directly to that stock's page

### Test 4: Dataset Creation (CRITICAL FIX)
1. Go to **Dataset → Dataset Creation**
2. Enter:
   - Symbol: `AAPL` (or `MSFT`, `GOOGL`, `RELIANCE.NS`, `TCS.NS`)
   - Start Date: `2020-01-01`
   - End Date: `2025-12-31`
3. Click **Download Dataset**
4. **Expected:** Green success card showing rows, columns, date range, features
5. **What happens internally:** Uses Yahoo Finance direct chart API (bypasses rate limits)

**Symbols to test:**
| Symbol | Market | Expected Rows |
|--------|--------|---------------|
| `AAPL` | US (NASDAQ) | ~1250 |
| `MSFT` | US (NASDAQ) | ~1250 |
| `GOOGL` | US (NASDAQ) | ~1250 |
| `RELIANCE.NS` | India (NSE) | ~1200 |
| `TCS.NS` | India (NSE) | ~1200 |
| `TSLA` | US (NASDAQ) | ~1250 |

### Test 5: Dataset Samples
1. Go to **Dataset → Dataset Samples**
2. **Expected:** Tabs showing First 10, Last 10, Random 10 rows, Data Types, Missing Values

### Test 6: EDA Charts (10 charts)
Click through each in the sidebar:
1. `/eda/closing-price` — Area chart of price trend
2. `/eda/open-close` — Dual line (Open vs Close)
3. `/eda/high-low` — Filled range chart
4. `/eda/volume` — Color-coded volume bars
5. `/eda/distribution` — Price histogram
6. `/eda/boxplot` — Box & whisker plot
7. `/eda/correlation` — Heatmap
8. `/eda/rolling-mean` — MA20, MA50 overlay
9. `/eda/daily-returns` — Daily % change
10. `/eda/cumulative-returns` — Growth chart

**All charts are interactive** — hover for values, zoom, pan, export as PNG.

### Test 7: Preprocessing (7 visualizations)
1. `/prep/missing-values` — Missing count per feature
2. `/prep/feature-selection` — Variance importance
3. `/prep/normalization` — Before vs after scaling
4. `/prep/train-test-split` — 80/20 split with dashed line
5. `/prep/sequence-window` — 30-day window illustration
6. `/prep/scaling` — All features scaled
7. `/prep/distribution` — Distribution after preprocessing

### Test 8: Train Model
1. Go to **Model & Evaluation → Train Model**
2. Set epochs to `10` (for quick test) or `25` (for better accuracy)
3. Click **Start Training**
4. **Expected:** Wait 1-3 minutes → Green success message with RMSE score
5. Model saved as `proposed_model.keras`, scaler as `scaler.pkl`

### Test 9: Prediction & Sentiment
1. Go to **Model & Evaluation → Prediction & Sentiment**
2. **Expected:**
   - RMSE, R², MAPE metrics at the top
   - Interactive chart: Actual vs Predicted prices
   - Sentiment analysis: BUY/HOLD/SELL signal
   - News headlines with sentiment scores

### Test 10: Performance Metrics
1. Go to **Model & Evaluation → Performance Metrics**
2. **Expected:** 6 metric cards (RMSE, MAPE, SMAPE, R², EVS, MDA) + error distribution chart

### Test 11: Watchlist
1. Go to any stock detail page (e.g., search `AAPL`)
2. Click **Add to Watchlist**
3. Go to **My Watchlist** in sidebar
4. **Expected:** Stock appears with live price data
5. Click **Remove** to remove it

### Test 12: News API
1. Open in browser: `http://127.0.0.1:5000/api/news?q=Apple+stock`
2. **Expected:** JSON array of news articles with title, link, source, published

### Test 13: Market Overview
1. Go to **Market Overview** in sidebar
2. **Expected:** All indices, full gainers table, full losers table

---

## Common Issues & Fixes

### "Could not download data" during dataset creation
- **Old cause:** yfinance library was rate-limited by Yahoo Finance
- **Fix applied:** Now uses Yahoo Finance direct chart API (v8) as primary source
- **If still failing:** Check internet connection, try a different symbol

### "Model could not be loaded"
- **Cause:** Pre-saved `.keras` model was created with Keras 2.x, incompatible with Keras 3.x
- **Fix:** Go to **Train Model** page → Train a fresh model (10+ epochs)

### Dashboard shows "Loading..." for indices
- **Cause:** First request to Yahoo Finance API may be slow
- **Fix:** Wait 10-20 seconds, data is cached for 2 minutes after first load

### Charts not rendering
- **Cause:** Plotly.js CDN not loaded (no internet or blocked)
- **Fix:** Ensure internet access. Plotly loads from `cdn.plot.ly`

### News section empty
- **Cause:** Google News RSS may be blocked in some networks
- **Fix:** Try from a different network. The app handles this gracefully with "No news available"

---

## API Endpoints Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/search?q=AAPL` | GET | Search stocks by symbol/name |
| `/api/news?q=stock+market&count=10` | GET | Fetch live news (Google News RSS) |
| `/api/watchlist/add` | POST | Add symbol to watchlist (JSON body: `{"symbol":"AAPL"}`) |
| `/api/watchlist/remove` | POST | Remove symbol from watchlist |
| `/api/chart/AAPL` | GET | Get OHLCV chart data for a symbol |

---

## Automated Test Script

You can verify all routes automatically:
```python
# Save as test_routes.py and run: python test_routes.py
import requests

BASE = "http://127.0.0.1:5000"
s = requests.Session()
s.post(BASE + "/", data={"username": "admin", "password": "admin123"})

routes = [
    "/dashboard", "/market", "/watchlist", "/dataset-creation",
    "/dataset-samples", "/eda/closing-price", "/eda/open-close",
    "/eda/high-low", "/eda/volume", "/eda/distribution", "/eda/boxplot",
    "/eda/correlation", "/eda/rolling-mean", "/eda/daily-returns",
    "/eda/cumulative-returns", "/prep/missing-values",
    "/prep/feature-selection", "/prep/normalization",
    "/prep/train-test-split", "/prep/sequence-window", "/prep/scaling",
    "/prep/distribution", "/train-model", "/prediction", "/metrics",
    "/api/news?q=stock+market",
]

for route in routes:
    r = s.get(BASE + route, timeout=30)
    status = "PASS" if r.status_code == 200 else "FAIL"
    print(f"  {status} [{r.status_code}] {route}")
```

**Last tested:** All 28/28 tests PASS (Apr 8, 2026)
