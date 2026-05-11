# StockPulse - How It Works (End-to-End)

This document explains how the StockPulse Financial Analytics Platform works from start to finish, covering every module, data flow, and the complete user journey.

---

## Design Reference

This project's UI/UX was designed using **MSN Money's financial dashboard** as the primary reference:
- **URL Reference:** `https://www.msn.com/en-in/money/watchlist`
- **Design Elements Adopted:** Dark theme color palette, sidebar navigation, stock watchlist layout, market indices ticker, card-based dashboard, responsive grid system

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER (Browser)                           │
│  Login → Dashboard → Market/Watchlist → EDA → Prediction        │
└────────────────────────┬────────────────────────────────────────┘
                         │ HTTP Requests
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Flask Web Server (app.py)                   │
│                                                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │
│  │   Auth   │  │  Market  │  │   EDA    │  │  Prediction  │   │
│  │  Routes  │  │  Routes  │  │  Routes  │  │   Routes     │   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘   │
│       │              │             │                │           │
│  ┌────▼─────┐  ┌────▼─────┐  ┌───▼──────┐  ┌─────▼──────┐   │
│  │ SQLite   │  │ yFinance │  │  Plotly  │  │ TensorFlow │   │
│  │ Database │  │   API    │  │  Charts  │  │ LSTM Model │   │
│  └──────────┘  └──────────┘  └──────────┘  └────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Complete User Journey (Step-by-Step)

### Step 1: Authentication (Login/Register)

**Files:** `app.py` (routes `/`, `/register`), `login.html`, `register.html`

1. User opens `http://127.0.0.1:5000` → Redirected to login page
2. Default credentials: `admin` / `admin123`
3. On registration, the system:
   - Creates user in SQLite `users` table
   - Seeds 10 default Indian stock symbols into their watchlist
   - Sets session cookie for authentication
4. All subsequent routes check `session["user"]` via the `@login_required` decorator

**Data Flow:**
```
Browser → POST /login → SQLite query → Session set → Redirect /dashboard
```

---

### Step 2: Dashboard

**Files:** `app.py` (route `/dashboard`), `dashboard.html`

The dashboard loads **three data sources simultaneously**:

1. **Market Indices** — Fetches live prices for SENSEX, NIFTY 50, BANK NIFTY, S&P 500, DOW JONES, NASDAQ, FTSE 100 using `yfinance.Ticker().info`
2. **Top Movers** — Downloads NIFTY 50 constituent data, calculates daily change %, sorts to find top 5 gainers and losers
3. **User Watchlist** — Queries SQLite for user's saved symbols, fetches live quotes for each

**Caching:** All market data is cached for 60-120 seconds using `flask-caching` to reduce API calls.

**Data Flow:**
```
/dashboard → fetch_indices() + fetch_top_movers() + watchlist query
           → yfinance API (cached)
           → render dashboard.html with live data
```

---

### Step 3: Market Overview

**Files:** `app.py` (route `/market`), `market.html`

Displays a comprehensive market overview with:
- All tracked market indices with price, change, and change %
- Full top gainers table (sorted by % gain)
- Full top losers table (sorted by % loss)

---

### Step 4: Stock Search & Detail

**Files:** `app.py` (routes `/api/search`, `/stock/<symbol>`), `stock_detail.html`

**Search Flow:**
1. User types in the top search bar
2. After 300ms debounce, JavaScript calls `/api/search?q=RELIANCE`
3. Backend uses `yfinance.Ticker(query)` to validate and fetch stock info
4. Results displayed as dropdown; clicking navigates to stock detail

**Stock Detail Page:**
1. Fetches full quote data: price, change, P/E ratio, market cap, 52-week high/low, volume, etc.
2. Generates interactive **candlestick chart** using Plotly with 6-month history
3. Fetches latest **news headlines** from `yfinance.Ticker().news`
4. Shows **Add/Remove from Watchlist** button

**Data Flow:**
```
Search bar → /api/search?q=... → yfinance → JSON response → JS renders dropdown
Click → /stock/RELIANCE.NS → yfinance full info → Plotly candlestick → render
```

---

### Step 5: Watchlist Management

**Files:** `app.py` (routes `/watchlist`, `/api/watchlist/add`, `/api/watchlist/remove`), `watchlist.html`

- Watchlist stored in SQLite `watchlist` table (user_id, symbol)
- Add/remove operations via POST API calls
- Watchlist page fetches live quotes for all saved symbols
- Per-user isolation (each user has their own watchlist)

---

### Step 6: Dataset Creation

**Files:** `app.py` (route `/dataset-creation`), `dataset_creation.html`

**This is the critical step that powers all EDA, preprocessing, and prediction features.**

**How to create a dataset:**
1. Navigate to **Dataset → Dataset Creation** in the sidebar
2. Enter a stock symbol (e.g., `RELIANCE.NS` for NSE, `AAPL` for US)
3. Select start date and end date
4. Click **Download Dataset**

**What happens internally (multi-source fallback):**
1. **Source 1 (Primary): Yahoo Finance Direct Chart API**
   - Calls `https://query1.finance.yahoo.com/v8/finance/chart/{symbol}` directly via HTTP
   - Bypasses yfinance library rate limits completely
   - Parses JSON response into pandas DataFrame
2. **Source 2 (Fallback): yfinance library** with custom session headers
3. Converts all numeric columns to proper float types
4. Drops rows with NaN values in critical columns
5. Saves as `src/static/dataset.csv`
6. Saves the symbol to `src/static/current_symbol.txt` (used by prediction for news)
7. Returns summary: row count, column count, date range, feature list

**Data Flow:**
```
Form POST → Yahoo Direct API (primary) → pandas DataFrame → clean → save CSV
          ↓ (if fails)
          → yfinance.download() with session → pandas DataFrame → clean → save CSV
          → summary dict → render dataset_creation.html
```

**Important Notes:**
- Symbol format: `.NS` suffix for NSE (India), `.BO` for BSE, no suffix for US stocks
- Requires active internet connection
- Minimum ~100 rows recommended for meaningful analysis
- The direct API approach solves the `YFRateLimitError` issue that blocked yfinance

---

### Step 7: Dataset Samples

**Files:** `app.py` (route `/dataset-samples`), `dataset_samples.html`

Loads `dataset.csv` and displays:
- **First 10 rows** — See how the data starts
- **Last 10 rows** — See most recent data
- **Random 10 rows** — Spot-check data quality
- **Data Types** — Verify columns are numeric
- **Missing Values** — Check data completeness

Uses tabbed navigation for clean presentation.

---

### Step 8: Exploratory Data Analysis (EDA)

**Files:** `app.py` (10 EDA routes), `eda_chart.html`

All EDA routes follow the same pattern:
1. Load dataset using `_load_dataset()` helper
2. Perform specific analysis using pandas/numpy
3. Create interactive Plotly chart
4. Serialize chart to JSON
5. Render using the shared `eda_chart.html` template

**Available EDA Charts:**

| Route | Chart | What It Shows |
|-------|-------|---------------|
| `/eda/closing-price` | Area chart | Price trend over time |
| `/eda/open-close` | Dual line | Intraday movement patterns |
| `/eda/high-low` | Filled range | Daily price volatility |
| `/eda/volume` | Color-coded bars | Trading activity (green=up day, red=down) |
| `/eda/distribution` | Histogram | How prices are distributed |
| `/eda/boxplot` | Box & whisker | Statistical spread of OHLCV |
| `/eda/correlation` | Heatmap | Feature-to-feature relationships |
| `/eda/rolling-mean` | Multi-line | MA20, MA50 overlaid on price |
| `/eda/daily-returns` | Line chart | Day-over-day % change |
| `/eda/cumulative-returns` | Filled area | Total investment growth |

**All charts are interactive** — zoom, pan, hover for exact values, export as PNG.

---

### Step 9: Preprocessing Visualizations

**Files:** `app.py` (7 preprocessing routes), `eda_chart.html` (shared template)

These visualizations show how data is prepared for the LSTM model:

| Route | Visualization | Purpose |
|-------|---------------|---------|
| `/prep/missing-values` | Bar chart | Count missing values per feature |
| `/prep/feature-selection` | Bar chart | Variance-based feature importance |
| `/prep/normalization` | Overlay chart | Before vs after Min-Max scaling |
| `/prep/train-test-split` | Split line | 80/20 temporal split visualization |
| `/prep/sequence-window` | Annotated chart | How 30-day windows feed into LSTM |
| `/prep/scaling` | Multi-line | All features scaled to [0,1] |
| `/prep/distribution` | Histogram | Distribution after preprocessing |

---

### Step 10: Train Model

**Files:** `app.py` (route `/train-model`), `train_model.html`

**Why this step exists:**
The original model file (`proposed_model.keras`) was saved with Keras 2.x. If you're running Keras 3.x (bundled with TensorFlow 2.19+), it cannot load due to incompatible GRU layer parameters. The Train Model page lets you build a fresh, compatible model.

**How to train:**
1. Navigate to **Model & Evaluation → Train Model**
2. Set number of epochs (default: 25, range: 5-100)
3. Click **Start Training**
4. Wait 1-5 minutes depending on dataset size

**What happens internally:**
```python
# 1. Load dataset
df = pd.read_csv("dataset.csv")
data = df[["Close"]].astype(float)

# 2. Scale to [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# 3. Create sliding windows (30-day sequences)
WINDOW = 30
for i in range(WINDOW, len(scaled_data)):
    X.append(scaled_data[i-WINDOW:i])  # 30 days of input
    y.append(scaled_data[i])            # Next day's price (target)

# 4. Split 80/20
X_train, X_test = X[:split], X[split:]

# 5. Build LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(30, 1)),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1),  # Single output: predicted price
])

# 6. Train
model.compile(optimizer="adam", loss="mse")
model.fit(X_train, y_train, epochs=25, batch_size=32)

# 7. Save
model.save("proposed_model.keras")
joblib.dump(scaler, "scaler.pkl")
```

**Output:** Saved model + scaler + RMSE score displayed on screen.

---

### Step 11: Prediction & Sentiment Analysis

**Files:** `app.py` (route `/prediction`), `prediction.html`

**Prediction Flow:**
1. Load trained model and scaler
2. Read dataset, scale Close prices
3. Create 30-day sliding windows
4. Split 80/20 (test set = last 20%)
5. Run `model.predict(X_test)`
6. Inverse-transform predictions back to real price scale
7. Calculate RMSE, R², MAPE

**Sentiment Analysis Flow:**
1. Read current stock symbol from `current_symbol.txt`
2. Fetch news headlines from `yfinance.Ticker().news`
3. Fallback: Google News RSS feed
4. Score each headline using keyword matching:
   - **Positive words:** rise, gain, surge, profit, bull, buy, growth, rally, strong...
   - **Negative words:** fall, drop, crash, loss, bear, sell, decline, weak...
5. Average score → Sentiment label (Positive/Negative/Neutral)
6. Generate signal: **BUY** (score > 0.2), **SELL** (score < -0.2), **HOLD** (otherwise)

**Data Flow:**
```
/prediction → load model + scaler → predict on test set → Plotly chart
            → fetch news → keyword sentiment → BUY/HOLD/SELL signal
            → render prediction.html with all data
```

---

### Step 12: Performance Metrics

**Files:** `app.py` (route `/metrics`), `metrics.html`

Runs the same prediction pipeline and calculates comprehensive metrics:

| Metric | Formula | Ideal Value |
|--------|---------|-------------|
| **RMSE** | √(mean((actual - predicted)²)) | Lower is better |
| **MAPE** | mean(|actual - predicted| / actual) × 100 | < 5% excellent |
| **SMAPE** | 100 × mean(|pred - actual| / ((|actual| + |pred|) / 2)) | < 10% good |
| **R² Score** | 1 - (SS_res / SS_tot) | > 0.95 strong fit |
| **EVS** | Explained Variance Score | Close to 1.0 |
| **MDA** | Mean Directional Accuracy | > 0.60 better than chance |

Also generates a **prediction error distribution histogram** — should be centered near 0.

---

## File-by-File Summary

| File | Purpose | Lines |
|------|---------|-------|
| `app.py` | Main Flask app with all routes, helpers, ML logic | ~1500 |
| `style.css` | Complete dark theme CSS (MSN Money-inspired) | ~750 |
| `masterpage.html` | Base template: sidebar, topbar, search, clock | ~186 |
| `login.html` | Authentication login form | ~46 |
| `register.html` | User registration form | ~46 |
| `dashboard.html` | Main dashboard with indices, watchlist, movers | ~155 |
| `market.html` | Market overview with gainers/losers tables | ~104 |
| `watchlist.html` | Personal watchlist with live data | ~93 |
| `stock_detail.html` | Individual stock page with chart & news | ~142 |
| `dataset_creation.html` | Dataset download form | ~110 |
| `dataset_samples.html` | Dataset inspection with tabs | ~136 |
| `eda_chart.html` | Shared template for all EDA/preprocessing charts | ~60 |
| `train_model.html` | Model training interface | ~75 |
| `prediction.html` | AI prediction + sentiment analysis page | ~113 |
| `metrics.html` | Model performance metrics dashboard | ~110 |

---

## Technology Decisions

| Decision | Reason |
|----------|--------|
| **Plotly over Matplotlib for charts** | Interactive (zoom, pan, hover), dark theme built-in, no image file saving needed |
| **SQLite over PostgreSQL** | Zero setup, file-based, perfect for single-user/academic use |
| **yFinance over paid APIs** | Free, reliable, covers global markets including Indian stocks |
| **Keyword sentiment over ML NLP** | No heavy model download, fast, transparent, good enough for demo |
| **Session auth over JWT** | Simpler for Flask, no token management needed |
| **flask-caching** | Reduces yFinance API calls, 60s cache on stock quotes |
| **LSTM over simpler models** | Industry standard for time-series, shows deep learning capability |

---

## Troubleshooting

### "Model could not be loaded"
**Cause:** The `.keras` file was saved with Keras 2.x but you have Keras 3.x.
**Fix:** Go to **Train Model** page and train a fresh model.

### "Dataset not found"
**Cause:** No dataset has been created yet.
**Fix:** Go to **Dataset Creation**, enter a symbol and date range, click Download.

### Slow dashboard loading
**Cause:** First load fetches live data from yFinance for multiple symbols.
**Fix:** Subsequent loads are cached (60s). This is normal on first access.

### "No data found for symbol"
**Cause:** Invalid ticker symbol or yFinance API issue.
**Fix:** Use correct format: `RELIANCE.NS` (NSE), `TCS.BO` (BSE), `AAPL` (US).

### Charts not rendering
**Cause:** Plotly.js CDN not loaded (offline/blocked).
**Fix:** Ensure internet access. Plotly loads from `cdn.plot.ly`.

---

## Quick Start Checklist

1. [ ] Activate venv: `venv\Scripts\activate`
2. [ ] Install deps: `pip install -r requirements.txt`
3. [ ] Start app: `cd src && python app.py`
4. [ ] Login: `admin` / `admin123`
5. [ ] Create dataset: Dataset Creation → Enter symbol → Download
6. [ ] Explore EDA: Click through all 10 EDA charts
7. [ ] View preprocessing: Check all 7 preprocessing visualizations
8. [ ] Train model: Model & Evaluation → Train Model → Start Training
9. [ ] Run prediction: Prediction & Sentiment → View results
10. [ ] Check metrics: Performance Metrics → Evaluate model quality
