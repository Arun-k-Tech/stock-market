"""
Stock Market Analytics & Forecasting Platform
A comprehensive Flask-based financial dashboard inspired by MSN Money.
Provides live market data, interactive charts, watchlists, EDA, and ML-based predictions.
"""

import os
import json
import sqlite3
import time
import threading
import hashlib
import urllib.parse
import requests as http_requests
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import feedparser
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import plotly
import plotly.graph_objects as go
import plotly.express as px
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, jsonify, flash
)
from flask_caching import Cache

# ---------------------------------------------------------------------------
# APP CONFIGURATION
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.secret_key = "yfinance_stock_ds_flask_2026_secure_key"
app.config["CACHE_TYPE"] = "SimpleCache"
app.config["CACHE_DEFAULT_TIMEOUT"] = 600

cache = Cache(app)

DB_NAME = os.path.join(BASE_DIR, "users.db")
DATASET_PATH = os.path.join(BASE_DIR, "static", "dataset.csv")
GRAPH_DIR = os.path.join(BASE_DIR, "static", "graphs")
MODEL_PATH = os.path.join(BASE_DIR, "static", "proposed_model.keras")
HNN_MODEL_PATH = os.path.join(BASE_DIR, "static", "hnn_model.keras")
SCALER_PATH = os.path.join(BASE_DIR, "static", "scaler.pkl")

DISK_CACHE_DIR = os.path.join(BASE_DIR, "static", "_cache")
os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(DISK_CACHE_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# MATPLOTLIB DARK THEME
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "figure.edgecolor": "#0f172a",
    "axes.facecolor": "#0f172a",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "axes.titlecolor": "#f8fafc",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#1e293b",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "text.color": "#f8fafc",
    "lines.linewidth": 2,
    "savefig.facecolor": "#0f172a",
    "savefig.edgecolor": "#0f172a",
})

# ---------------------------------------------------------------------------
# DEFAULT MARKET SYMBOLS
# ---------------------------------------------------------------------------
INDIAN_INDICES = {
    "^BSESN": "SENSEX",
    "^NSEI": "NIFTY 50",
    "^NSEBANK": "BANK NIFTY",
}

GLOBAL_INDICES = {
    "^GSPC": "S&P 500",
    "^DJI": "DOW JONES",
    "^IXIC": "NASDAQ",
    "^FTSE": "FTSE 100",
}

DEFAULT_WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS", "LT.NS",
    "WIPRO.NS", "TATAMOTORS.NS", "MARUTI.NS", "ONGC.NS", "NTPC.NS",
]

# ---------------------------------------------------------------------------
# LAZY-LOAD ML MODEL
# ---------------------------------------------------------------------------
_model = None
_hnn_model = None
_scaler = None


def get_model():
    global _model
    if _model is None:
        try:
            from tensorflow.keras.models import load_model
            _model = load_model(MODEL_PATH)
        except Exception as e:
            print(f"[WARN] Could not load LSTM model: {e}")
    return _model


def get_hnn_model():
    global _hnn_model
    if _hnn_model is None:
        try:
            from tensorflow.keras.models import load_model
            _hnn_model = load_model(HNN_MODEL_PATH)
        except Exception as e:
            print(f"[WARN] Could not load HNN model: {e}")
    return _hnn_model


def get_scaler():
    global _scaler
    if _scaler is None:
        try:
            import joblib
            _scaler = joblib.load(SCALER_PATH)
        except Exception as e:
            print(f"[WARN] Could not load scaler: {e}")
    return _scaler


# ---------------------------------------------------------------------------
# YAHOO FINANCE THROTTLED + CACHED API (eliminates rate limits)
# ---------------------------------------------------------------------------
YF_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
}

# Global throttle: minimum seconds between Yahoo HTTP requests
_yf_lock = threading.Lock()
_yf_last_request = 0.0
YF_MIN_INTERVAL = 0.6  # 600ms between requests (~100 req/min max)


def _disk_cache_path(key):
    """Return path for a disk-cached JSON file."""
    h = hashlib.md5(key.encode()).hexdigest()
    return os.path.join(DISK_CACHE_DIR, f"{h}.json")


def _disk_cache_get(key, max_age_seconds=600):
    """Read from disk cache if fresh enough."""
    path = _disk_cache_path(key)
    try:
        if os.path.exists(path):
            age = time.time() - os.path.getmtime(path)
            if age < max_age_seconds:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
    except Exception:
        pass
    return None


def _disk_cache_set(key, data):
    """Write data to disk cache."""
    try:
        path = _disk_cache_path(key)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


def _throttled_yahoo_get(url, timeout=15):
    """
    Make a throttled GET request to Yahoo Finance.
    Ensures minimum interval between requests + retry with backoff.
    """
    global _yf_last_request
    max_retries = 3
    for attempt in range(max_retries):
        with _yf_lock:
            elapsed = time.time() - _yf_last_request
            if elapsed < YF_MIN_INTERVAL:
                time.sleep(YF_MIN_INTERVAL - elapsed)
            _yf_last_request = time.time()
        try:
            resp = http_requests.get(url, headers=YF_HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 429:
                wait = (2 ** attempt) * 2  # 2s, 4s, 8s
                print(f"[THROTTLE] 429 rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
                continue
            return resp  # non-429 error, return as-is
        except http_requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return None
        except Exception:
            return None
    return None


def yahoo_chart_api(symbol, start_date, end_date, interval="1d"):
    """Fetch OHLCV data with throttle + disk cache (cache: 30 min)."""
    cache_key = f"chart_{symbol}_{start_date}_{end_date}_{interval}"

    # Check disk cache first (30 min TTL)
    cached = _disk_cache_get(cache_key, max_age_seconds=1800)
    if cached:
        df = pd.DataFrame(cached)
        if not df.empty:
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df

    try:
        ts1 = int(time.mktime(datetime.strptime(start_date, "%Y-%m-%d").timetuple()))
        ts2 = int(time.mktime(datetime.strptime(end_date, "%Y-%m-%d").timetuple()))
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
            f"?period1={ts1}&period2={ts2}&interval={interval}"
        )
        resp = _throttled_yahoo_get(url)
        if resp is None or resp.status_code != 200:
            return None

        data = resp.json()
        result = data.get("chart", {}).get("result", [])
        if not result:
            return None

        r = result[0]
        timestamps = r.get("timestamp", [])
        quote = r.get("indicators", {}).get("quote", [{}])[0]

        if not timestamps:
            return None

        df = pd.DataFrame({
            "Date": pd.to_datetime(timestamps, unit="s").strftime("%Y-%m-%d"),
            "Open": quote.get("open", []),
            "High": quote.get("high", []),
            "Low": quote.get("low", []),
            "Close": quote.get("close", []),
            "Volume": quote.get("volume", []),
        })
        df = df.dropna(subset=["Close"])
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna()
        df.reset_index(drop=True, inplace=True)
        if not df.empty:
            _disk_cache_set(cache_key, df.to_dict(orient="list"))
            return df
        return None

    except Exception as e:
        print(f"[WARN] yahoo_chart_api({symbol}): {e}")
        return None


def yahoo_quote_api(symbol):
    """Fetch real-time quote with throttle + disk cache (cache: 5 min)."""
    cache_key = f"quote_{symbol}"

    # Check disk cache first (5 min TTL)
    cached = _disk_cache_get(cache_key, max_age_seconds=300)
    if cached and cached.get("price", 0) > 0:
        return cached

    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=5d"
        resp = _throttled_yahoo_get(url, timeout=10)
        if resp is None or resp.status_code != 200:
            # Return stale cache if available (any age)
            stale = _disk_cache_get(cache_key, max_age_seconds=86400)
            if stale and stale.get("price", 0) > 0:
                print(f"[CACHE] Returning stale quote for {symbol}")
                return stale
            return None

        data = resp.json()
        result = data.get("chart", {}).get("result", [])
        if not result:
            return None

        r = result[0]
        meta = r.get("meta", {})
        quote = r.get("indicators", {}).get("quote", [{}])[0]

        price = safe_float(meta.get("regularMarketPrice", 0))
        prev_close = safe_float(meta.get("chartPreviousClose") or meta.get("previousClose", 0))

        if price == 0 and quote.get("close"):
            closes = [c for c in quote["close"] if c is not None]
            if closes:
                price = safe_float(closes[-1])

        if prev_close == 0 and quote.get("close"):
            closes = [c for c in quote["close"] if c is not None]
            if len(closes) >= 2:
                prev_close = safe_float(closes[-2])

        change = price - prev_close
        change_pct = (change / prev_close * 100) if prev_close != 0 else 0

        highs = [h for h in (quote.get("high") or []) if h is not None]
        lows = [lo for lo in (quote.get("low") or []) if lo is not None]
        opens = [o for o in (quote.get("open") or []) if o is not None]
        volumes = [v for v in (quote.get("volume") or []) if v is not None]

        result_data = {
            "symbol": symbol,
            "name": meta.get("shortName") or meta.get("longName") or symbol.replace(".NS", "").replace(".BO", ""),
            "price": round(price, 2),
            "change": round(change, 2),
            "changePct": round(change_pct, 2),
            "high": round(safe_float(highs[-1]) if highs else 0, 2),
            "low": round(safe_float(lows[-1]) if lows else 0, 2),
            "open": round(safe_float(opens[-1]) if opens else 0, 2),
            "volume": int(volumes[-1]) if volumes else 0,
            "marketCap": 0,
            "pe": 0,
            "week52High": 0,
            "week52Low": 0,
            "avgVolume": 0,
            "dividend": 0,
            "sector": meta.get("exchangeName", "N/A"),
            "industry": meta.get("instrumentType", "N/A"),
            "currency": meta.get("currency", "USD"),
            "exchange": meta.get("exchangeName", ""),
        }

        if result_data["price"] > 0:
            _disk_cache_set(cache_key, result_data)
        return result_data

    except Exception as e:
        print(f"[WARN] yahoo_quote_api({symbol}): {e}")
        # Return stale cache on error
        stale = _disk_cache_get(cache_key, max_age_seconds=86400)
        if stale and stale.get("price", 0) > 0:
            return stale
        return None


def yahoo_history_period(symbol, period="6mo", interval="1d"):
    """Fetch history by period string (e.g. '6mo','1y') with throttle + cache."""
    cache_key = f"hist_{symbol}_{period}_{interval}"
    cached = _disk_cache_get(cache_key, max_age_seconds=1800)
    if cached:
        df = pd.DataFrame(cached)
        if not df.empty:
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df

    try:
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
            f"?interval={interval}&range={period}"
        )
        resp = _throttled_yahoo_get(url)
        if resp is None or resp.status_code != 200:
            # Return stale cache
            stale = _disk_cache_get(cache_key, max_age_seconds=86400)
            if stale:
                return pd.DataFrame(stale)
            return None

        data = resp.json()
        result = data.get("chart", {}).get("result", [])
        if not result:
            return None

        r = result[0]
        timestamps = r.get("timestamp", [])
        quote = r.get("indicators", {}).get("quote", [{}])[0]
        if not timestamps:
            return None

        df = pd.DataFrame({
            "Date": pd.to_datetime(timestamps, unit="s").strftime("%Y-%m-%d"),
            "Open": quote.get("open", []),
            "High": quote.get("high", []),
            "Low": quote.get("low", []),
            "Close": quote.get("close", []),
            "Volume": quote.get("volume", []),
        })
        df = df.dropna(subset=["Close"])
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna()
        df.reset_index(drop=True, inplace=True)
        if not df.empty:
            _disk_cache_set(cache_key, df.to_dict(orient="list"))
            return df
        return None
    except Exception as e:
        print(f"[WARN] yahoo_history_period({symbol}): {e}")
        return None


def download_stock_data(symbol, start_date, end_date):
    """
    Download historical OHLCV data using throttled Yahoo direct API.
    No yfinance library dependency — all via cached HTTP calls.
    """
    print(f"[INFO] Downloading {symbol} ({start_date} to {end_date})...")
    df = yahoo_chart_api(symbol, start_date, end_date)
    if df is not None and len(df) > 0:
        print(f"[INFO] Got {len(df)} rows for {symbol}")
        return df, None

    error_msg = (
        f"Could not download data for '{symbol}'. Yahoo Finance may be temporarily unavailable.<br>"
        "<br><strong>Tip:</strong> Data is cached — try again in a moment, or use a well-known symbol like "
        "<code>AAPL</code>, <code>MSFT</code>, <code>GOOGL</code>, <code>RELIANCE.NS</code>, or <code>TCS.NS</code>."
    )
    return None, error_msg


# ---------------------------------------------------------------------------
# LIVE NEWS (Google News RSS - free, no API key needed)
# ---------------------------------------------------------------------------
def fetch_live_news(query="stock market", count=10):
    """Fetch live news from Google News RSS feed."""
    try:
        encoded_q = urllib.parse.quote(query)
        url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-IN&gl=IN&ceid=IN:en"
        feed = feedparser.parse(url)
        articles = []
        for entry in feed.entries[:count]:
            articles.append({
                "title": entry.get("title", ""),
                "link": entry.get("link", ""),
                "source": entry.get("source", {}).get("title", "Google News"),
                "published": entry.get("published", ""),
            })
        return articles
    except Exception as e:
        print(f"[WARN] fetch_live_news: {e}")
        return []


def fetch_stock_news(symbol, count=8):
    """Fetch news for a specific stock symbol using Google News RSS (no Yahoo dependency)."""
    clean_name = symbol.replace(".NS", "").replace(".BO", "").replace("^", "")
    return fetch_live_news(f"{clean_name} stock", count)


# ---------------------------------------------------------------------------
# DATABASE
# ---------------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(user_id, symbol)
        )
    """)
    # Default admin user
    try:
        cursor.execute(
            "INSERT OR IGNORE INTO users (username, password) VALUES (?, ?)",
            ("admin", "admin123")
        )
    except Exception:
        pass
    conn.commit()
    conn.close()


def get_user_id(username):
    conn = get_db()
    row = conn.execute(
        "SELECT id FROM users WHERE username=?", (username,)
    ).fetchone()
    conn.close()
    return row["id"] if row else None


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def login_required(f):
    """Decorator to require login."""
    from functools import wraps

    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def get_symbol():
    path = os.path.join(BASE_DIR, "static", "current_symbol.txt")
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except Exception:
        return "RELIANCE.NS"


def safe_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


@cache.memoize(timeout=300)
def fetch_quote(symbol):
    """Fetch real-time quote via throttled + cached Yahoo direct API only."""
    empty = {
        "symbol": symbol, "name": symbol, "price": 0, "change": 0,
        "changePct": 0, "high": 0, "low": 0, "open": 0, "volume": 0,
        "marketCap": 0, "pe": 0, "week52High": 0, "week52Low": 0,
        "avgVolume": 0, "dividend": 0, "sector": "N/A", "industry": "N/A",
    }
    q = yahoo_quote_api(symbol)
    if q and q.get("price", 0) > 0:
        return q
    return empty


@cache.memoize(timeout=600)
def fetch_indices():
    """Fetch all major index quotes using throttled + cached direct API."""
    all_indices = {**INDIAN_INDICES, **GLOBAL_INDICES}
    results = []
    for sym, name in all_indices.items():
        try:
            q = yahoo_quote_api(sym)
            if q and q.get("price", 0) > 0:
                results.append({
                    "symbol": sym, "name": name,
                    "price": q["price"], "change": q["change"],
                    "changePct": q["changePct"],
                })
        except Exception:
            pass
    return results


@cache.memoize(timeout=600)
def fetch_top_movers():
    """Fetch top gainers and losers using throttled + cached direct API."""
    nifty50 = [
        "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
        "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS", "LT.NS",
        "WIPRO.NS", "TATAMOTORS.NS", "MARUTI.NS", "ONGC.NS", "NTPC.NS",
        "HCLTECH.NS", "BAJFINANCE.NS", "AXISBANK.NS", "SUNPHARMA.NS", "TITAN.NS",
    ]
    movers = []
    for sym in nifty50:
        try:
            q = yahoo_quote_api(sym)
            if q and q.get("price", 0) > 0:
                movers.append({
                    "symbol": sym,
                    "name": sym.replace(".NS", "").replace(".BO", ""),
                    "price": q["price"], "change": q["change"],
                    "changePct": q["changePct"],
                })
        except Exception:
            pass

    gainers = sorted(movers, key=lambda x: x["changePct"], reverse=True)[:5]
    losers = sorted(movers, key=lambda x: x["changePct"])[:5]
    return gainers, losers


def format_large_number(num):
    if num >= 1e12:
        return f"{num/1e12:.2f}T"
    elif num >= 1e9:
        return f"{num/1e9:.2f}B"
    elif num >= 1e7:
        return f"{num/1e7:.2f}Cr"
    elif num >= 1e5:
        return f"{num/1e5:.2f}L"
    elif num >= 1e3:
        return f"{num/1e3:.1f}K"
    return str(num)


def create_plotly_chart(df, chart_type="line", title="", x_col="Date", y_col="Close"):
    """Generate interactive Plotly chart as JSON."""
    if chart_type == "candlestick":
        fig = go.Figure(data=[go.Candlestick(
            x=df[x_col],
            open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"],
            increasing_line_color="#22c55e",
            decreasing_line_color="#ef4444",
        )])
    elif chart_type == "area":
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[y_col], mode="lines",
            fill="tozeroy", fillcolor="rgba(59,130,246,0.1)",
            line=dict(color="#3b82f6", width=2), name=y_col,
        ))
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[y_col], mode="lines",
            line=dict(color="#3b82f6", width=2), name=y_col,
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(
            gridcolor="#1e293b", zerolinecolor="#334155",
            showgrid=True, gridwidth=1,
        ),
        yaxis=dict(
            gridcolor="#1e293b", zerolinecolor="#334155",
            showgrid=True, gridwidth=1,
        ),
        margin=dict(l=50, r=30, t=50, b=50),
        height=450,
        hovermode="x unified",
        legend=dict(font=dict(color="#e2e8f0")),
    )
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


# ---------------------------------------------------------------------------
# JINJA FILTERS
# ---------------------------------------------------------------------------
@app.template_filter("fmt_num")
def fmt_num_filter(value):
    return format_large_number(value)


@app.template_filter("fmt_price")
def fmt_price_filter(value):
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return "0.00"


@app.context_processor
def inject_globals():
    return {
        "current_year": datetime.now().year,
        "app_name": "StockPulse",
    }


# ===================================================================
#  AUTH ROUTES
# ===================================================================
@app.route("/", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("dashboard"))

    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password)
        ).fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect(url_for("dashboard"))
        else:
            error = "Invalid username or password"

    return render_template("login.html", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not username or not password:
            error = "Username and password are required"
        elif password != confirm:
            error = "Passwords do not match"
        else:
            conn = get_db()
            try:
                conn.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    (username, password)
                )
                conn.commit()
                conn.close()
                # Seed default watchlist
                uid = get_user_id(username)
                if uid:
                    conn2 = get_db()
                    for sym in DEFAULT_WATCHLIST[:10]:
                        try:
                            conn2.execute(
                                "INSERT OR IGNORE INTO watchlist (user_id, symbol) VALUES (?, ?)",
                                (uid, sym)
                            )
                        except Exception:
                            pass
                    conn2.commit()
                    conn2.close()
                session["user"] = username
                return redirect(url_for("dashboard"))
            except sqlite3.IntegrityError:
                error = "Username already exists"
                conn.close()

    return render_template("register.html", error=error)


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


# ===================================================================
#  DASHBOARD
# ===================================================================
@app.route("/dashboard")
@login_required
def dashboard():
    indices = fetch_indices()
    gainers, losers = fetch_top_movers()

    # Get user watchlist
    uid = get_user_id(session["user"])
    watchlist_quotes = []
    if uid:
        conn = get_db()
        rows = conn.execute(
            "SELECT symbol FROM watchlist WHERE user_id=? ORDER BY added_at DESC", (uid,)
        ).fetchall()
        conn.close()
        for row in rows[:15]:
            q = fetch_quote(row["symbol"])
            if q["price"] > 0:
                watchlist_quotes.append(q)

    # Live market news
    news = fetch_live_news("stock market India", 6)

    return render_template(
        "dashboard.html",
        indices=indices,
        gainers=gainers,
        losers=losers,
        watchlist=watchlist_quotes,
        news=news,
    )


# ===================================================================
#  STOCK DETAIL
# ===================================================================
@app.route("/stock/<symbol>")
@login_required
def stock_detail(symbol):
    quote = fetch_quote(symbol)

    # Historical chart data (throttled + cached, no yfinance)
    period = request.args.get("period", "6mo")
    hist = yahoo_history_period(symbol, period=period)

    chart_json = "{}"
    if hist is not None and not hist.empty:
        chart_json = create_plotly_chart(hist, "candlestick", f"{quote['name']} Price Chart")

    # News (with Google News RSS fallback)
    news_items = fetch_stock_news(symbol, 8)
    # Normalize keys for template
    for item in news_items:
        if "source" in item and "publisher" not in item:
            item["publisher"] = item["source"]

    # Check if in watchlist
    uid = get_user_id(session["user"])
    in_watchlist = False
    if uid:
        conn = get_db()
        row = conn.execute(
            "SELECT id FROM watchlist WHERE user_id=? AND symbol=?", (uid, symbol)
        ).fetchone()
        conn.close()
        in_watchlist = row is not None

    return render_template(
        "stock_detail.html",
        quote=quote,
        chart_json=chart_json,
        news=news_items,
        period=period,
        in_watchlist=in_watchlist,
    )


# ===================================================================
#  WATCHLIST API
# ===================================================================
@app.route("/api/watchlist/add", methods=["POST"])
@login_required
def watchlist_add():
    symbol = request.json.get("symbol", "").strip().upper()
    uid = get_user_id(session["user"])
    if uid and symbol:
        conn = get_db()
        try:
            conn.execute(
                "INSERT OR IGNORE INTO watchlist (user_id, symbol) VALUES (?, ?)",
                (uid, symbol)
            )
            conn.commit()
        except Exception:
            pass
        conn.close()
    return jsonify({"status": "ok"})


@app.route("/api/watchlist/remove", methods=["POST"])
@login_required
def watchlist_remove():
    symbol = request.json.get("symbol", "").strip().upper()
    uid = get_user_id(session["user"])
    if uid and symbol:
        conn = get_db()
        conn.execute(
            "DELETE FROM watchlist WHERE user_id=? AND symbol=?", (uid, symbol)
        )
        conn.commit()
        conn.close()
    return jsonify({"status": "ok"})


# ===================================================================
#  SEARCH API (Yahoo autocomplete + local fallback)
# ===================================================================
POPULAR_STOCKS = [
    # --- NIFTY 50 (NSE India) ---
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "TCS.NS", "name": "Tata Consultancy Services", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "INFY.NS", "name": "Infosys", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "SBIN.NS", "name": "State Bank of India", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "BHARTIARTL.NS", "name": "Bharti Airtel", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "ITC.NS", "name": "ITC Limited", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "LT.NS", "name": "Larsen & Toubro", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "WIPRO.NS", "name": "Wipro", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "TATAMOTORS.NS", "name": "Tata Motors", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "MARUTI.NS", "name": "Maruti Suzuki", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "HCLTECH.NS", "name": "HCL Technologies", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "BAJFINANCE.NS", "name": "Bajaj Finance", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "AXISBANK.NS", "name": "Axis Bank", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "SUNPHARMA.NS", "name": "Sun Pharma", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "TITAN.NS", "name": "Titan Company", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "ONGC.NS", "name": "Oil & Natural Gas Corp", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "NTPC.NS", "name": "NTPC Limited", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "TATASTEEL.NS", "name": "Tata Steel", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "ADANIENT.NS", "name": "Adani Enterprises", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "POWERGRID.NS", "name": "Power Grid Corp", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "HINDUNILVR.NS", "name": "Hindustan Unilever", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "ASIANPAINT.NS", "name": "Asian Paints", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "BAJAJFINSV.NS", "name": "Bajaj Finserv", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "ULTRACEMCO.NS", "name": "UltraTech Cement", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "NESTLEIND.NS", "name": "Nestle India", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "TECHM.NS", "name": "Tech Mahindra", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "M&M.NS", "name": "Mahindra & Mahindra", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "DRREDDY.NS", "name": "Dr Reddys Laboratories", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "CIPLA.NS", "name": "Cipla", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "COALINDIA.NS", "name": "Coal India", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "DIVISLAB.NS", "name": "Divis Laboratories", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "EICHERMOT.NS", "name": "Eicher Motors", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "GRASIM.NS", "name": "Grasim Industries", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "HEROMOTOCO.NS", "name": "Hero MotoCorp", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "HINDALCO.NS", "name": "Hindalco Industries", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "INDUSINDBK.NS", "name": "IndusInd Bank", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "JSWSTEEL.NS", "name": "JSW Steel", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "ADANIPORTS.NS", "name": "Adani Ports", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "APOLLOHOSP.NS", "name": "Apollo Hospitals", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "BPCL.NS", "name": "Bharat Petroleum", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "BRITANNIA.NS", "name": "Britannia Industries", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "TATACONSUM.NS", "name": "Tata Consumer Products", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "VEDL.NS", "name": "Vedanta Limited", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "ZOMATO.NS", "name": "Zomato", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "PAYTM.NS", "name": "Paytm (One97 Communications)", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "IRCTC.NS", "name": "IRCTC", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "HAL.NS", "name": "Hindustan Aeronautics", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "TATAPOWER.NS", "name": "Tata Power", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "DMART.NS", "name": "Avenue Supermarts (DMart)", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "BAJAJ-AUTO.NS", "name": "Bajaj Auto", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "PIDILITIND.NS", "name": "Pidilite Industries", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "SIEMENS.NS", "name": "Siemens India", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "GODREJCP.NS", "name": "Godrej Consumer Products", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "DABUR.NS", "name": "Dabur India", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "IOC.NS", "name": "Indian Oil Corporation", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "PNB.NS", "name": "Punjab National Bank", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "BANKBARODA.NS", "name": "Bank of Baroda", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "TRENT.NS", "name": "Trent Limited", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "DLF.NS", "name": "DLF Limited", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "IDEA.NS", "name": "Vodafone Idea", "exchange": "NSE", "type": "EQUITY"},
    {"symbol": "YESBANK.NS", "name": "Yes Bank", "exchange": "NSE", "type": "EQUITY"},
    # --- US STOCKS (NASDAQ / NYSE) ---
    {"symbol": "AAPL", "name": "Apple Inc", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "MSFT", "name": "Microsoft Corp", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "GOOGL", "name": "Alphabet (Google)", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "GOOG", "name": "Alphabet Class C", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "AMZN", "name": "Amazon.com Inc", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "TSLA", "name": "Tesla Inc", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "META", "name": "Meta Platforms (Facebook)", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "NVDA", "name": "NVIDIA Corp", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "NFLX", "name": "Netflix Inc", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "AMD", "name": "Advanced Micro Devices", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "INTC", "name": "Intel Corp", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "CRM", "name": "Salesforce Inc", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "ORCL", "name": "Oracle Corp", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "ADBE", "name": "Adobe Inc", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "PYPL", "name": "PayPal Holdings", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "UBER", "name": "Uber Technologies", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "SPOT", "name": "Spotify Technology", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "SQ", "name": "Block Inc (Square)", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "SHOP", "name": "Shopify Inc", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "SNAP", "name": "Snap Inc", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "DIS", "name": "Walt Disney Co", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "BA", "name": "Boeing Co", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "JPM", "name": "JPMorgan Chase", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "V", "name": "Visa Inc", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "MA", "name": "Mastercard Inc", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "BAC", "name": "Bank of America", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "WMT", "name": "Walmart Inc", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "KO", "name": "Coca-Cola Co", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "PEP", "name": "PepsiCo Inc", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "NKE", "name": "Nike Inc", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "JNJ", "name": "Johnson & Johnson", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "PFE", "name": "Pfizer Inc", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "UNH", "name": "UnitedHealth Group", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "XOM", "name": "Exxon Mobil Corp", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "CVX", "name": "Chevron Corp", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "GS", "name": "Goldman Sachs", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "MS", "name": "Morgan Stanley", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "BRK-B", "name": "Berkshire Hathaway", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "COIN", "name": "Coinbase Global", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "PLTR", "name": "Palantir Technologies", "exchange": "NYSE", "type": "EQUITY"},
    {"symbol": "SOFI", "name": "SoFi Technologies", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "RIVN", "name": "Rivian Automotive", "exchange": "NASDAQ", "type": "EQUITY"},
    {"symbol": "LCID", "name": "Lucid Group", "exchange": "NASDAQ", "type": "EQUITY"},
    # --- INDICES ---
    {"symbol": "^NSEI", "name": "NIFTY 50", "exchange": "NSE", "type": "INDEX"},
    {"symbol": "^BSESN", "name": "SENSEX", "exchange": "BSE", "type": "INDEX"},
    {"symbol": "^NSEBANK", "name": "BANK NIFTY", "exchange": "NSE", "type": "INDEX"},
    {"symbol": "^GSPC", "name": "S&P 500", "exchange": "US", "type": "INDEX"},
    {"symbol": "^DJI", "name": "Dow Jones Industrial Average", "exchange": "US", "type": "INDEX"},
    {"symbol": "^IXIC", "name": "NASDAQ Composite", "exchange": "US", "type": "INDEX"},
    {"symbol": "^FTSE", "name": "FTSE 100", "exchange": "UK", "type": "INDEX"},
    {"symbol": "^N225", "name": "Nikkei 225", "exchange": "JP", "type": "INDEX"},
    # --- CRYPTO ---
    {"symbol": "BTC-USD", "name": "Bitcoin USD", "exchange": "CRYPTO", "type": "CRYPTOCURRENCY"},
    {"symbol": "ETH-USD", "name": "Ethereum USD", "exchange": "CRYPTO", "type": "CRYPTOCURRENCY"},
    {"symbol": "SOL-USD", "name": "Solana USD", "exchange": "CRYPTO", "type": "CRYPTOCURRENCY"},
    {"symbol": "BNB-USD", "name": "Binance Coin USD", "exchange": "CRYPTO", "type": "CRYPTOCURRENCY"},
    {"symbol": "XRP-USD", "name": "XRP USD", "exchange": "CRYPTO", "type": "CRYPTOCURRENCY"},
    {"symbol": "DOGE-USD", "name": "Dogecoin USD", "exchange": "CRYPTO", "type": "CRYPTOCURRENCY"},
]


def _yahoo_autocomplete(query):
    """Search via Yahoo Finance autocomplete API (throttled + cached)."""
    cache_key = f"search_{query.lower()}"
    cached = _disk_cache_get(cache_key, max_age_seconds=3600)  # cache 1 hour
    if cached:
        return cached
    try:
        url = f"https://query1.finance.yahoo.com/v1/finance/search?q={urllib.parse.quote(query)}&quotesCount=10&newsCount=0"
        resp = _throttled_yahoo_get(url, timeout=8)
        if resp is None or resp.status_code != 200:
            return []
        data = resp.json()
        results = []
        for q in data.get("quotes", [])[:10]:
            results.append({
                "symbol": q.get("symbol", ""),
                "name": q.get("shortname") or q.get("longname") or q.get("symbol", ""),
                "exchange": q.get("exchange", ""),
                "type": q.get("quoteType", ""),
            })
        if results:
            _disk_cache_set(cache_key, results)
        return results
    except Exception:
        return []


@app.route("/api/search")
@login_required
def api_search():
    query = request.args.get("q", "").strip()
    if len(query) < 1:
        return jsonify([])

    # LOCAL-FIRST: ranked search across 120+ stocks (instant, no API call)
    q_lower = query.lower()
    scored = []
    for stock in POPULAR_STOCKS:
        sym_lower = stock["symbol"].lower()
        name_lower = stock["name"].lower()
        # Priority: symbol starts-with (3), name starts-with (2), contains (1)
        if sym_lower.startswith(q_lower) or sym_lower.replace(".ns", "").replace(".bo", "").startswith(q_lower):
            scored.append((3, stock))
        elif name_lower.startswith(q_lower):
            scored.append((2, stock))
        elif q_lower in sym_lower or q_lower in name_lower:
            scored.append((1, stock))
    scored.sort(key=lambda x: -x[0])
    local_results = [s[1] for s in scored[:5]]

    if local_results:
        return jsonify(local_results)

    # Only hit Yahoo autocomplete if local search found nothing
    results = _yahoo_autocomplete(query)
    if results:
        return jsonify(results[:5])

    # Last resort: return the query as a direct symbol
    return jsonify([{
        "symbol": query.upper(),
        "name": query.upper(),
        "exchange": "Direct",
        "type": "EQUITY",
    }])


# ===================================================================
#  NEWS API
# ===================================================================
@app.route("/api/news")
@login_required
def api_news():
    query = request.args.get("q", "stock market")
    count = min(int(request.args.get("count", 10)), 20)
    articles = fetch_live_news(query, count)
    return jsonify(articles)


# ===================================================================
#  MARKET OVERVIEW
# ===================================================================
@app.route("/market")
@login_required
def market_overview():
    indices = fetch_indices()
    gainers, losers = fetch_top_movers()
    return render_template(
        "market.html",
        indices=indices,
        gainers=gainers,
        losers=losers,
    )


# ===================================================================
#  WATCHLIST PAGE
# ===================================================================
@app.route("/watchlist")
@login_required
def watchlist_page():
    uid = get_user_id(session["user"])
    watchlist_quotes = []
    if uid:
        conn = get_db()
        rows = conn.execute(
            "SELECT symbol FROM watchlist WHERE user_id=? ORDER BY added_at DESC", (uid,)
        ).fetchall()
        conn.close()
        for row in rows:
            q = fetch_quote(row["symbol"])
            watchlist_quotes.append(q)

    return render_template("watchlist.html", watchlist=watchlist_quotes)


# ===================================================================
#  DATASET CREATION
# ===================================================================
@app.route("/dataset-creation", methods=["GET", "POST"])
@login_required
def dataset_creation():
    summary = None
    error = None

    if request.method == "POST":
        symbol = request.form.get("symbol", "").strip().upper()
        start_date = request.form.get("start_date", "")
        end_date = request.form.get("end_date", "")

        if not symbol or not start_date or not end_date:
            error = "All fields are required"
        else:
            df, dl_error = download_stock_data(symbol, start_date, end_date)

            if df is not None and not df.empty:
                df.to_csv(DATASET_PATH, index=False)

                sym_path = os.path.join(BASE_DIR, "static", "current_symbol.txt")
                with open(sym_path, "w") as f:
                    f.write(symbol)

                summary = {
                    "symbol": symbol,
                    "rows": df.shape[0],
                    "columns": df.shape[1],
                    "start": str(df["Date"].min())[:10],
                    "end": str(df["Date"].max())[:10],
                    "features": list(df.columns),
                    "source": "Yahoo Finance Direct API",
                }
            else:
                error = dl_error or f"No data found for symbol '{symbol}'"

    return render_template("dataset_creation.html", summary=summary, error=error)


# ===================================================================
#  DATASET SAMPLES
# ===================================================================
@app.route("/dataset-samples")
@login_required
def dataset_samples():
    if not os.path.exists(DATASET_PATH):
        return render_template("dataset_samples.html", error="Dataset not found. Please create the dataset first.")

    df = pd.read_csv(DATASET_PATH)
    first_10 = df.head(10).to_dict("records")
    last_10 = df.tail(10).to_dict("records")
    random_10 = df.sample(min(10, len(df))).to_dict("records")
    columns = list(df.columns)
    dtypes = {col: str(df[col].dtype) for col in df.columns}
    missing = df.isnull().sum().to_dict()
    stats = df.describe().round(2).to_dict()

    return render_template(
        "dataset_samples.html",
        first_10=first_10,
        last_10=last_10,
        random_10=random_10,
        columns=columns,
        dtypes=dtypes,
        missing=missing,
        stats=stats,
        total_rows=len(df),
    )


# ===================================================================
#  EDA ROUTES
# ===================================================================
def _load_dataset():
    """Load dataset or return None with error message."""
    if not os.path.exists(DATASET_PATH):
        return None, "Dataset not found. Please create the dataset first."
    df = pd.read_csv(DATASET_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, None


@app.route("/eda/closing-price")
@login_required
def eda_closing_price():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Closing Price Over Time")

    chart_json = create_plotly_chart(df, "area", "Closing Price Over Time", "Date", "Close")
    return render_template("eda_chart.html", chart_json=chart_json, title="Closing Price Over Time",
                           description="The closing price trend shows how the stock's value has changed over the selected period.")


@app.route("/eda/open-close")
@login_required
def eda_open_close():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Open vs Close Price")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Open"], name="Open", line=dict(color="#f59e0b", width=2)))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Close", line=dict(color="#3b82f6", width=2)))
    fig.update_layout(
        title=dict(text="Open vs Close Price Trend", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450, hovermode="x unified",
        legend=dict(font=dict(color="#e2e8f0")),
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Open vs Close Price",
                           description="Comparing opening and closing prices reveals intraday price movement patterns.")


@app.route("/eda/high-low")
@login_required
def eda_high_low():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="High-Low Price Range")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Date"], y=df["High"], name="High", line=dict(color="#22c55e", width=2)))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Low"], name="Low", line=dict(color="#ef4444", width=2),
                             fill="tonexty", fillcolor="rgba(239,68,68,0.05)"))
    fig.update_layout(
        title=dict(text="High-Low Price Range", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450, hovermode="x unified",
        legend=dict(font=dict(color="#e2e8f0")),
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="High-Low Price Range",
                           description="The spread between daily highs and lows indicates price volatility.")


@app.route("/eda/volume")
@login_required
def eda_volume():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Trading Volume")

    fig = go.Figure()
    colors = ["#22c55e" if c >= o else "#ef4444" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], marker_color=colors, name="Volume"))
    fig.update_layout(
        title=dict(text="Trading Volume Over Time", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Trading Volume",
                           description="Volume bars show the number of shares traded, colored by price direction.")


@app.route("/eda/distribution")
@login_required
def eda_distribution():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Price Distribution")

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=df["Close"], nbinsx=40, marker_color="#3b82f6", opacity=0.8, name="Close"))
    fig.update_layout(
        title=dict(text="Price Distribution (Closing Price)", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(title="Closing Price", gridcolor="#1e293b"),
        yaxis=dict(title="Frequency", gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Price Distribution",
                           description="Distribution of closing prices shows the most frequent price ranges.")


@app.route("/eda/boxplot")
@login_required
def eda_boxplot():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Boxplot Analysis")

    fig = go.Figure()
    for col in ["Open", "High", "Low", "Close"]:
        fig.add_trace(go.Box(y=df[col], name=col, marker_color="#3b82f6"))
    fig.update_layout(
        title=dict(text="OHLC Boxplot (Outlier Detection)", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        yaxis=dict(gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Boxplot Analysis",
                           description="Box plots reveal the median, quartiles, and outliers in price data.")


@app.route("/eda/correlation")
@login_required
def eda_correlation():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Correlation Heatmap")

    numeric_df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    corr = numeric_df.corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale="RdBu_r", zmin=-1, zmax=1,
        text=np.round(corr.values, 2), texttemplate="%{text}",
        textfont=dict(color="white"),
    ))
    fig.update_layout(
        title=dict(text="Correlation Heatmap (OHLCV)", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        margin=dict(l=80, r=30, t=50, b=80), height=500,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Correlation Heatmap",
                           description="Heatmap shows correlations between OHLCV features. Values near 1 or -1 indicate strong relationships.")


@app.route("/eda/rolling-mean")
@login_required
def eda_rolling_mean():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Rolling Mean & Volatility")

    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["MA50"] = df["Close"].rolling(window=50).mean()
    df["Volatility"] = df["Close"].rolling(window=20).std()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Close", line=dict(color="#64748b", width=1), opacity=0.5))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["MA20"], name="MA 20", line=dict(color="#3b82f6", width=2)))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["MA50"], name="MA 50", line=dict(color="#f59e0b", width=2)))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Volatility"], name="Volatility", line=dict(color="#ef4444", width=1, dash="dot"), yaxis="y2"))
    fig.update_layout(
        title=dict(text="Rolling Mean & Volatility", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b", title="Price"),
        yaxis2=dict(overlaying="y", side="right", title="Volatility", gridcolor="#1e293b"),
        margin=dict(l=50, r=60, t=50, b=50), height=450, hovermode="x unified",
        legend=dict(font=dict(color="#e2e8f0")),
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Rolling Mean & Volatility",
                           description="Moving averages smooth price data. Volatility (rolling std) measures price uncertainty.")


@app.route("/eda/daily-returns")
@login_required
def eda_daily_returns():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Daily Returns")

    df["DailyReturn"] = df["Close"].pct_change() * 100

    fig = go.Figure()
    colors = ["#22c55e" if r >= 0 else "#ef4444" for r in df["DailyReturn"]]
    fig.add_trace(go.Bar(x=df["Date"], y=df["DailyReturn"], marker_color=colors, name="Daily Return %"))
    fig.add_hline(y=0, line_dash="dash", line_color="#64748b")
    fig.update_layout(
        title=dict(text="Daily Returns (%)", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b", title="Return (%)"),
        margin=dict(l=50, r=30, t=50, b=50), height=450,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Daily Returns",
                           description="Daily returns show the percentage change in closing price day over day.")


@app.route("/eda/cumulative-returns")
@login_required
def eda_cumulative_returns():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Cumulative Returns")

    df["CumReturn"] = (1 + df["Close"].pct_change()).cumprod() - 1

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Date"], y=df["CumReturn"] * 100, mode="lines",
                             fill="tozeroy", fillcolor="rgba(34,197,94,0.1)",
                             line=dict(color="#22c55e", width=2), name="Cumulative Return %"))
    fig.add_hline(y=0, line_dash="dash", line_color="#64748b")
    fig.update_layout(
        title=dict(text="Cumulative Returns", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b", title="Cumulative Return (%)"),
        margin=dict(l=50, r=30, t=50, b=50), height=450, hovermode="x unified",
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Cumulative Returns",
                           description="Cumulative returns track total growth of an investment over the entire period.")


# ===================================================================
#  PREPROCESSING ROUTES
# ===================================================================
@app.route("/prep/missing-values")
@login_required
def preprocessing_missing():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Missing Values Analysis")

    missing = df.isnull().sum()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=missing.index.tolist(), y=missing.values.tolist(),
                         marker_color="#3b82f6", text=missing.values.tolist(), textposition="auto"))
    fig.update_layout(
        title=dict(text="Missing Values Per Feature", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=400,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Missing Values Analysis",
                           description="This chart shows the count of missing values for each feature in the dataset.")


@app.route("/prep/normalization")
@login_required
def preprocessing_normalization():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Normalization")

    close = df["Close"].dropna()
    close_norm = (close - close.min()) / (close.max() - close.min())

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=close.values, mode="lines", name="Original", line=dict(color="#64748b"), opacity=0.6))
    fig.add_trace(go.Scatter(y=close_norm.values, mode="lines", name="Normalized (Min-Max)", line=dict(color="#3b82f6", width=2)))
    fig.update_layout(
        title=dict(text="Before vs After Normalization", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(title="Time Index", gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450, hovermode="x unified",
        legend=dict(font=dict(color="#e2e8f0")),
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Normalization (Min-Max)",
                           description="Min-Max normalization scales values to [0, 1] range for consistent model training.")


@app.route("/prep/sequence-window")
@login_required
def preprocessing_sequence_window():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Sequence Window")

    close = df["Close"].dropna().reset_index(drop=True)
    window_size = 30
    start_idx = 50

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=close.values, mode="lines", name="Close Price", line=dict(color="#64748b"), opacity=0.5))
    fig.add_vrect(x0=start_idx, x1=start_idx + window_size,
                  fillcolor="rgba(59,130,246,0.2)", line_width=0,
                  annotation_text=f"Window (size={window_size})", annotation_position="top left")
    fig.add_vrect(x0=start_idx + window_size, x1=start_idx + window_size + 1,
                  fillcolor="rgba(239,68,68,0.4)", line_width=0,
                  annotation_text="Target", annotation_position="top left")
    fig.update_layout(
        title=dict(text="Sequence Window Illustration", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(title="Time Index", gridcolor="#1e293b"), yaxis=dict(title="Price", gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Sequence Window",
                           description="LSTM models use sliding windows of past N days to predict the next day's price.")


@app.route("/prep/scaling")
@login_required
def prep_scaling():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Feature Scaling")

    features = ["Open", "High", "Low", "Close", "Volume"]
    numeric_df = df[features].apply(pd.to_numeric, errors="coerce")
    scaled_df = (numeric_df - numeric_df.min()) / (numeric_df.max() - numeric_df.min())

    fig = go.Figure()
    colors = ["#3b82f6", "#22c55e", "#f59e0b", "#ef4444", "#8b5cf6"]
    for i, col in enumerate(features):
        fig.add_trace(go.Scatter(y=scaled_df[col].values, mode="lines", name=f"{col} (scaled)", line=dict(color=colors[i], width=1.5)))
    fig.update_layout(
        title=dict(text="Feature Scaling Comparison", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(title="Time Index", gridcolor="#1e293b"), yaxis=dict(title="Scaled Value [0,1]", gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450, hovermode="x unified",
        legend=dict(font=dict(color="#e2e8f0")),
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Feature Scaling",
                           description="All OHLCV features scaled to [0,1] range for comparable magnitudes in training.")


@app.route("/prep/distribution")
@login_required
def prep_distribution():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Data Distribution")

    close = df["Close"].dropna()
    close_scaled = (close - close.min()) / (close.max() - close.min())

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=close_scaled, nbinsx=40, marker_color="#8b5cf6", opacity=0.8, name="Scaled Close"))
    fig.update_layout(
        title=dict(text="Data Distribution After Preprocessing", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(title="Scaled Close Price", gridcolor="#1e293b"),
        yaxis=dict(title="Frequency", gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=400,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Data Distribution After Preprocessing",
                           description="Distribution of scaled closing prices shows how values are spread after normalization.")


@app.route("/prep/feature-selection")
@login_required
def preprocessing_feature():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Feature Selection")

    features = ["Open", "High", "Low", "Close", "Volume"]
    numeric_df = df[features].apply(pd.to_numeric, errors="coerce")
    variances = numeric_df.var()

    fig = go.Figure()
    fig.add_trace(go.Bar(x=variances.index.tolist(), y=variances.values.tolist(),
                         marker_color=["#3b82f6", "#22c55e", "#f59e0b", "#ef4444", "#8b5cf6"],
                         text=[f"{v:.2f}" for v in variances.values], textposition="auto"))
    fig.update_layout(
        title=dict(text="Feature Selection by Variance", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(title="Variance", gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=400,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Feature Selection (Variance)",
                           description="Features with higher variance carry more information and are preferred for model training.")


@app.route("/prep/train-test-split")
@login_required
def preprocessing_train_test_split():
    df, error = _load_dataset()
    if error:
        return render_template("eda_chart.html", error=error, title="Train-Test Split")

    df = df.dropna(subset=["Close"])
    split_index = int(len(df) * 0.8)
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train["Date"], y=train["Close"], name="Training (80%)", line=dict(color="#3b82f6", width=2)))
    fig.add_trace(go.Scatter(x=test["Date"], y=test["Close"], name="Testing (20%)", line=dict(color="#ef4444", width=2)))
    split_date = str(df["Date"].iloc[split_index])
    fig.add_shape(type="line", x0=split_date, x1=split_date, y0=0, y1=1, yref="paper",
                  line=dict(color="#f59e0b", width=2, dash="dash"))
    fig.add_annotation(x=split_date, y=1, yref="paper", text="Split Point",
                       showarrow=False, font=dict(color="#f59e0b", size=12), yshift=10)
    fig.update_layout(
        title=dict(text="Train-Test Data Split (80/20)", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(title="Close Price", gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450, hovermode="x unified",
        legend=dict(font=dict(color="#e2e8f0")),
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    return render_template("eda_chart.html", chart_json=chart_json, title="Train-Test Split",
                           description="Time-series split ensures the model is tested on future unseen data, not random samples.")


# ===================================================================
#  TRAIN MODEL
# ===================================================================
@app.route("/train-model", methods=["GET", "POST"])
@login_required
def train_model():
    """Train LSTM or HNN (CNN-LSTM Hybrid) model from the current dataset."""
    if not os.path.exists(DATASET_PATH):
        return render_template("train_model.html", error="Dataset not found. Create a dataset first.")

    status = None
    if request.method == "POST":
        try:
            from sklearn.preprocessing import MinMaxScaler
            import joblib

            model_type = request.form.get("model_type", "lstm").lower()

            df = pd.read_csv(DATASET_PATH)
            data = df[["Close"]].astype(float)
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data)

            WINDOW = 30
            X, y = [], []
            for i in range(WINDOW, len(scaled_data)):
                X.append(scaled_data[i - WINDOW:i])
                y.append(scaled_data[i])
            X = np.array(X)
            y = np.array(y)

            split = int(len(X) * 0.8)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            from tensorflow import keras

            epochs = int(request.form.get("epochs", 25))
            epochs = min(max(epochs, 5), 100)

            if model_type == "hnn":
                # HNN: CNN-LSTM Hybrid Neural Network
                model = keras.Sequential([
                    keras.layers.Conv1D(filters=64, kernel_size=3, activation="relu",
                                        input_shape=(WINDOW, 1), padding="same"),
                    keras.layers.BatchNormalization(),
                    keras.layers.MaxPooling1D(pool_size=2),
                    keras.layers.Conv1D(filters=32, kernel_size=3, activation="relu", padding="same"),
                    keras.layers.BatchNormalization(),
                    keras.layers.LSTM(50, return_sequences=True),
                    keras.layers.Dropout(0.25),
                    keras.layers.LSTM(30, return_sequences=False),
                    keras.layers.Dropout(0.25),
                    keras.layers.Dense(32, activation="relu"),
                    keras.layers.Dense(16, activation="relu"),
                    keras.layers.Dense(1),
                ])
                model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
                save_path = HNN_MODEL_PATH
                model_label = "HNN (CNN-LSTM Hybrid)"
            else:
                # LSTM model
                model = keras.Sequential([
                    keras.layers.LSTM(64, return_sequences=True, input_shape=(WINDOW, 1)),
                    keras.layers.Dropout(0.2),
                    keras.layers.LSTM(32, return_sequences=False),
                    keras.layers.Dropout(0.2),
                    keras.layers.Dense(16, activation="relu"),
                    keras.layers.Dense(1),
                ])
                model.compile(optimizer="adam", loss="mse")
                save_path = MODEL_PATH
                model_label = "LSTM"

            model.fit(X_train, y_train, epochs=epochs, batch_size=32,
                      validation_split=0.1, verbose=0)

            # Save model & scaler
            model.save(save_path)
            joblib.dump(scaler, SCALER_PATH)

            # Reset cached model/scaler
            global _model, _hnn_model, _scaler
            if model_type == "hnn":
                _hnn_model = model
            else:
                _model = model
            _scaler = scaler

            # Quick eval
            pred = model.predict(X_test, verbose=0)
            y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
            pred_inv = scaler.inverse_transform(pred)
            rmse = float(np.sqrt(np.mean((y_test_inv - pred_inv) ** 2)))

            status = {
                "success": True,
                "message": f"{model_label} model trained successfully! ({epochs} epochs, RMSE: {rmse:.2f})",
                "epochs": epochs,
                "rmse": round(rmse, 2),
                "samples": len(X),
                "model_type": model_type,
            }
        except Exception as e:
            status = {"success": False, "message": f"Training failed: {str(e)}"}

    # Check which models exist
    lstm_exists = os.path.exists(MODEL_PATH)
    hnn_exists = os.path.exists(HNN_MODEL_PATH)

    return render_template("train_model.html", status=status,
                           lstm_exists=lstm_exists, hnn_exists=hnn_exists)


# ===================================================================
#  PREDICTION & SENTIMENT
# ===================================================================
def _run_prediction():
    """Common prediction logic."""
    model = get_model()
    scaler = get_scaler()

    if model is None or scaler is None:
        return None, None, None, (
            "Model could not be loaded. This usually means the saved model was created with an older Keras version. "
            "Please go to <a href='/train-model'>Train Model</a> to train a fresh model from your dataset."
        )

    if not os.path.exists(DATASET_PATH):
        return None, None, None, "Dataset not found. Please create the dataset first."

    df = pd.read_csv(DATASET_PATH)
    data = df[["Close"]].astype(float)
    scaled_data = scaler.transform(data)

    WINDOW = 30
    X, y = [], []
    for i in range(WINDOW, len(scaled_data)):
        X.append(scaled_data[i - WINDOW:i])
        y.append(scaled_data[i])

    X = np.array(X)
    y = np.array(y)

    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]

    pred = model.predict(X_test, verbose=0)
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
    pred_inv = scaler.inverse_transform(pred)

    return y_test_inv, pred_inv, df, None


@app.route("/prediction")
@login_required
def prediction():
    y_test_inv, pred_inv, df, error = _run_prediction()
    if error:
        return render_template("prediction.html", error=error)

    # Create prediction chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=y_test_inv.flatten(), mode="lines", name="Actual", line=dict(color="#3b82f6", width=2)))
    fig.add_trace(go.Scatter(y=pred_inv.flatten(), mode="lines", name="Predicted", line=dict(color="#f59e0b", width=2)))
    fig.update_layout(
        title=dict(text="Predicted vs Actual Price", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(title="Test Samples", gridcolor="#1e293b"),
        yaxis=dict(title="Price", gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=450, hovermode="x unified",
        legend=dict(font=dict(color="#e2e8f0")),
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    # Metrics
    from sklearn.metrics import mean_squared_error, r2_score
    rmse = np.sqrt(mean_squared_error(y_test_inv, pred_inv))
    r2 = r2_score(y_test_inv, pred_inv)
    epsilon = 1e-10
    mape = np.mean(np.abs((y_test_inv - pred_inv) / (y_test_inv + epsilon))) * 100

    # Symbol & Sentiment
    symbol = get_symbol()
    headlines = []
    sentiment_score = 0
    sentiment_label = "Neutral"
    direction = "HOLD"

    try:
        clean_name = symbol.replace(".NS", "").replace(".BO", "").replace("^", "")
        query = urllib.parse.quote(clean_name + " stock")
        url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
        feed = feedparser.parse(url)
        for entry in feed.entries[:5]:
            if entry.title and entry.title.strip():
                headlines.append(entry.title.strip())
    except Exception:
        pass

    # Simple keyword-based sentiment (no heavy ML dependency)
    positive_words = {"rise", "gain", "up", "surge", "profit", "bull", "buy", "growth", "high", "positive", "rally", "strong", "outperform", "beat"}
    negative_words = {"fall", "drop", "down", "crash", "loss", "bear", "sell", "decline", "low", "negative", "weak", "underperform", "miss", "cut"}

    scores = []
    for h in headlines:
        words = set(h.lower().split())
        pos = len(words & positive_words)
        neg = len(words & negative_words)
        if pos > neg:
            scores.append(1)
        elif neg > pos:
            scores.append(-1)
        else:
            scores.append(0)

    if scores:
        sentiment_score = sum(scores) / len(scores)
    if sentiment_score > 0.2:
        direction = "BUY"
        sentiment_label = "Positive"
    elif sentiment_score < -0.2:
        direction = "SELL"
        sentiment_label = "Negative"
    else:
        direction = "HOLD"
        sentiment_label = "Neutral"

    if not headlines:
        headlines = ["No recent news available"]

    return render_template(
        "prediction.html",
        chart_json=chart_json,
        symbol=symbol,
        headlines=headlines,
        sentiment_score=round(sentiment_score, 3),
        sentiment_label=sentiment_label,
        direction=direction,
        rmse=round(rmse, 2),
        r2=round(r2, 4),
        mape=round(mape, 2),
    )


# ===================================================================
#  METRICS
# ===================================================================
@app.route("/metrics")
@login_required
def metrics():
    y_test_inv, pred_inv, df, error = _run_prediction()
    if error:
        return render_template("metrics.html", error=error)

    from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score

    epsilon = 1e-10
    rmse = np.sqrt(mean_squared_error(y_test_inv, pred_inv))
    mape = np.mean(np.abs((y_test_inv - pred_inv) / (y_test_inv + epsilon))) * 100
    smape = 100 * np.mean(np.abs(pred_inv - y_test_inv) / ((np.abs(y_test_inv) + np.abs(pred_inv)) / 2 + epsilon))
    r2 = r2_score(y_test_inv, pred_inv)
    evs = explained_variance_score(y_test_inv, pred_inv)

    direction_true = np.sign(y_test_inv[1:] - y_test_inv[:-1])
    direction_pred = np.sign(pred_inv[1:] - pred_inv[:-1])
    mda = np.mean(direction_true == direction_pred)

    metrics_data = {
        "RMSE": round(float(rmse), 4),
        "MAPE (%)": round(float(mape), 4),
        "SMAPE (%)": round(float(smape), 4),
        "R² Score": round(float(r2), 4),
        "EVS": round(float(evs), 4),
        "MDA": round(float(mda), 4),
    }

    # Error distribution chart
    errors = (y_test_inv - pred_inv).flatten()
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=errors, nbinsx=40, marker_color="#8b5cf6", name="Prediction Error"))
    fig.add_vline(x=0, line_dash="dash", line_color="#f59e0b")
    fig.update_layout(
        title=dict(text="Prediction Error Distribution", font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8"),
        xaxis=dict(title="Error (Actual - Predicted)", gridcolor="#1e293b"),
        yaxis=dict(title="Frequency", gridcolor="#1e293b"),
        margin=dict(l=50, r=30, t=50, b=50), height=400,
    )
    chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    return render_template("metrics.html", metrics=metrics_data, chart_json=chart_json)


# ===================================================================
#  INVESTMENT ADVISOR
# ===================================================================
def _compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))


def _compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _compute_bollinger(series, period=20, std_dev=2):
    sma = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std
    return upper, sma, lower


@app.route("/invest-advisor", methods=["GET", "POST"])
@login_required
def invest_advisor():
    """Investment Advisory: What, How much, How long, Best exit, Profit alerts."""
    result = None
    error = None
    symbol = request.form.get("symbol", "").strip().upper() or request.args.get("symbol", "").strip().upper()
    investment_amount = safe_float(request.form.get("investment", 100000))
    risk_level = request.form.get("risk", "moderate")  # conservative, moderate, aggressive
    target_profit_pct = safe_float(request.form.get("target_profit", 10))

    if symbol and (request.method == "POST" or request.args.get("symbol")):
        try:
            # Fetch historical data (1 year) — throttled + cached, no yfinance
            df = yahoo_history_period(symbol, period="1y")

            if df is None or len(df) < 60:
                error = f"Insufficient data for '{symbol}'. Need at least 60 trading days."
            else:
                close = df["Close"].astype(float)
                current_price = float(close.iloc[-1])

                # --- TECHNICAL INDICATORS ---
                rsi = _compute_rsi(close)
                rsi_val = float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50
                macd_line, signal_line, macd_hist = _compute_macd(close)
                macd_val = float(macd_line.iloc[-1]) if not pd.isna(macd_line.iloc[-1]) else 0
                signal_val = float(signal_line.iloc[-1]) if not pd.isna(signal_line.iloc[-1]) else 0
                bb_upper, bb_mid, bb_lower = _compute_bollinger(close)
                bb_upper_val = float(bb_upper.iloc[-1]) if not pd.isna(bb_upper.iloc[-1]) else current_price
                bb_lower_val = float(bb_lower.iloc[-1]) if not pd.isna(bb_lower.iloc[-1]) else current_price

                sma_20 = float(close.rolling(20).mean().iloc[-1])
                sma_50 = float(close.rolling(50).mean().iloc[-1])
                sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma_50

                # Daily returns & volatility
                daily_returns = close.pct_change().dropna()
                avg_daily_return = float(daily_returns.mean())
                daily_volatility = float(daily_returns.std())
                annual_volatility = daily_volatility * np.sqrt(252) * 100
                sharpe = (avg_daily_return / (daily_volatility + 1e-10)) * np.sqrt(252)

                # --- SCORING SYSTEM ---
                score = 0
                reasons = []

                # RSI
                if rsi_val < 30:
                    score += 2
                    reasons.append(("RSI Oversold", f"RSI = {rsi_val:.1f} (< 30 = strong buy signal)", "positive"))
                elif rsi_val < 40:
                    score += 1
                    reasons.append(("RSI Near Oversold", f"RSI = {rsi_val:.1f}", "positive"))
                elif rsi_val > 70:
                    score -= 2
                    reasons.append(("RSI Overbought", f"RSI = {rsi_val:.1f} (> 70 = sell signal)", "negative"))
                elif rsi_val > 60:
                    score -= 1
                    reasons.append(("RSI Elevated", f"RSI = {rsi_val:.1f}", "warning"))
                else:
                    reasons.append(("RSI Neutral", f"RSI = {rsi_val:.1f}", "neutral"))

                # MACD
                if macd_val > signal_val and macd_val > 0:
                    score += 2
                    reasons.append(("MACD Bullish", "MACD above signal line & positive", "positive"))
                elif macd_val > signal_val:
                    score += 1
                    reasons.append(("MACD Crossover", "MACD crossed above signal", "positive"))
                elif macd_val < signal_val and macd_val < 0:
                    score -= 2
                    reasons.append(("MACD Bearish", "MACD below signal line & negative", "negative"))
                else:
                    score -= 1
                    reasons.append(("MACD Weakening", "MACD below signal line", "warning"))

                # Moving Average Trend
                if current_price > sma_20 > sma_50:
                    score += 2
                    reasons.append(("Uptrend", "Price > SMA20 > SMA50 (bullish alignment)", "positive"))
                elif current_price < sma_20 < sma_50:
                    score -= 2
                    reasons.append(("Downtrend", "Price < SMA20 < SMA50 (bearish alignment)", "negative"))
                else:
                    reasons.append(("Mixed Trend", "Moving averages not aligned", "neutral"))

                # Bollinger Bands
                if current_price < bb_lower_val:
                    score += 1
                    reasons.append(("Below Bollinger Lower", "Price near lower band (potential bounce)", "positive"))
                elif current_price > bb_upper_val:
                    score -= 1
                    reasons.append(("Above Bollinger Upper", "Price above upper band (may pull back)", "warning"))

                # Momentum
                pct_5d = float((close.iloc[-1] / close.iloc[-6] - 1) * 100) if len(close) >= 6 else 0
                pct_20d = float((close.iloc[-1] / close.iloc[-21] - 1) * 100) if len(close) >= 21 else 0
                if pct_5d > 0 and pct_20d > 0:
                    score += 1
                    reasons.append(("Positive Momentum", f"5D: +{pct_5d:.1f}%, 20D: +{pct_20d:.1f}%", "positive"))
                elif pct_5d < 0 and pct_20d < 0:
                    score -= 1
                    reasons.append(("Negative Momentum", f"5D: {pct_5d:.1f}%, 20D: {pct_20d:.1f}%", "negative"))

                # --- 1) WHAT TO INVEST (recommendation) ---
                if score >= 4:
                    recommendation = "STRONG BUY"
                    rec_color = "green"
                elif score >= 2:
                    recommendation = "BUY"
                    rec_color = "green"
                elif score >= 0:
                    recommendation = "HOLD"
                    rec_color = "yellow"
                elif score >= -2:
                    recommendation = "SELL"
                    rec_color = "red"
                else:
                    recommendation = "STRONG SELL"
                    rec_color = "red"

                # --- 2) HOW MUCH TO INVEST (position sizing) ---
                risk_pct = {"conservative": 0.02, "moderate": 0.05, "aggressive": 0.10}
                risk_fraction = risk_pct.get(risk_level, 0.05)
                max_loss_per_trade = investment_amount * risk_fraction
                stop_loss_pct = daily_volatility * 2 * 100
                stop_loss_pct = max(stop_loss_pct, 2.0)
                position_size = max_loss_per_trade / (stop_loss_pct / 100)
                position_size = min(position_size, investment_amount)
                shares = int(position_size / current_price) if current_price > 0 else 0

                # --- 3) HOW LONG TO INVEST ---
                if score >= 3 and annual_volatility < 25:
                    hold_period = "6-12 months (strong trend, low volatility)"
                    hold_days = 180
                elif score >= 1:
                    hold_period = "3-6 months (moderate trend)"
                    hold_days = 90
                elif score >= 0:
                    hold_period = "1-3 months (short-term hold)"
                    hold_days = 45
                else:
                    hold_period = "Avoid or exit within 1-2 weeks"
                    hold_days = 10

                # --- 4) BEST EXIT TIME (predicted future price) ---
                exit_targets = []
                for days, label in [(7, "1 Week"), (30, "1 Month"), (90, "3 Months")]:
                    proj_price = current_price * (1 + avg_daily_return * days)
                    proj_range_low = current_price * (1 + (avg_daily_return - daily_volatility) * days)
                    proj_range_high = current_price * (1 + (avg_daily_return + daily_volatility) * days)
                    gain_pct = (proj_price / current_price - 1) * 100
                    exit_targets.append({
                        "period": label,
                        "price": round(proj_price, 2),
                        "low": round(proj_range_low, 2),
                        "high": round(proj_range_high, 2),
                        "gain_pct": round(gain_pct, 2),
                    })

                # Best exit = first target above target_profit_pct
                best_exit = None
                for et in exit_targets:
                    if et["gain_pct"] >= target_profit_pct:
                        best_exit = et
                        break
                if not best_exit and exit_targets:
                    best_exit = exit_targets[-1]

                # --- 5) PROFIT ALERT LEVELS ---
                alerts = []
                for pct in [5, 10, 15, 20, 25]:
                    target_price = current_price * (1 + pct / 100)
                    alerts.append({
                        "pct": pct,
                        "price": round(target_price, 2),
                        "reached": current_price >= target_price,
                    })

                # --- CHARTS ---
                # Price + Bollinger Bands chart
                fig1 = go.Figure()
                fig1.add_trace(go.Scatter(x=df["Date"], y=close, name="Price", line=dict(color="#3b82f6", width=2)))
                fig1.add_trace(go.Scatter(x=df["Date"], y=bb_upper, name="BB Upper", line=dict(color="#64748b", width=1, dash="dot")))
                fig1.add_trace(go.Scatter(x=df["Date"], y=bb_lower, name="BB Lower", line=dict(color="#64748b", width=1, dash="dot"),
                                          fill="tonexty", fillcolor="rgba(100,116,139,0.05)"))
                fig1.add_trace(go.Scatter(x=df["Date"], y=close.rolling(20).mean(), name="SMA 20", line=dict(color="#f59e0b", width=1.5)))
                fig1.add_trace(go.Scatter(x=df["Date"], y=close.rolling(50).mean(), name="SMA 50", line=dict(color="#22c55e", width=1.5)))
                fig1.update_layout(
                    title=dict(text=f"{symbol} - Technical Analysis", font=dict(color="#f8fafc", size=16)),
                    paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", font=dict(color="#94a3b8"),
                    xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b"),
                    margin=dict(l=50, r=30, t=50, b=50), height=420, hovermode="x unified",
                    legend=dict(font=dict(color="#e2e8f0")),
                )
                chart_price = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)

                # RSI chart
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=df["Date"], y=rsi, name="RSI", line=dict(color="#8b5cf6", width=2)))
                fig2.add_hline(y=70, line_dash="dash", line_color="#ef4444", annotation_text="Overbought")
                fig2.add_hline(y=30, line_dash="dash", line_color="#22c55e", annotation_text="Oversold")
                fig2.add_hrect(y0=30, y1=70, fillcolor="rgba(139,92,246,0.05)", line_width=0)
                fig2.update_layout(
                    title=dict(text="RSI (14)", font=dict(color="#f8fafc", size=14)),
                    paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", font=dict(color="#94a3b8"),
                    xaxis=dict(gridcolor="#1e293b"), yaxis=dict(range=[0, 100], gridcolor="#1e293b"),
                    margin=dict(l=50, r=30, t=40, b=40), height=250,
                )
                chart_rsi = json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)

                quote = yahoo_quote_api(symbol) or {"name": symbol, "price": current_price, "change": 0, "changePct": 0}

                result = {
                    "symbol": symbol,
                    "name": quote.get("name", symbol),
                    "current_price": current_price,
                    "recommendation": recommendation,
                    "rec_color": rec_color,
                    "score": score,
                    "reasons": reasons,
                    "investment_amount": investment_amount,
                    "risk_level": risk_level,
                    "position_size": round(position_size, 2),
                    "shares": shares,
                    "stop_loss_pct": round(stop_loss_pct, 2),
                    "stop_loss_price": round(current_price * (1 - stop_loss_pct / 100), 2),
                    "hold_period": hold_period,
                    "hold_days": hold_days,
                    "exit_targets": exit_targets,
                    "best_exit": best_exit,
                    "target_profit_pct": target_profit_pct,
                    "alerts": alerts,
                    "rsi": round(rsi_val, 2),
                    "macd": round(macd_val, 2),
                    "signal": round(signal_val, 2),
                    "sma_20": round(sma_20, 2),
                    "sma_50": round(sma_50, 2),
                    "annual_volatility": round(annual_volatility, 2),
                    "sharpe": round(sharpe, 2),
                    "chart_price": chart_price,
                    "chart_rsi": chart_rsi,
                }
        except Exception as e:
            error = f"Analysis failed: {str(e)}"

    return render_template("invest_advisor.html", result=result, error=error,
                           symbol=symbol, investment=investment_amount,
                           risk=risk_level, target_profit=target_profit_pct)


# ===================================================================
#  LIVE CHART API
# ===================================================================
@app.route("/api/chart/<symbol>")
@login_required
def api_chart(symbol):
    period = request.args.get("period", "6mo")
    interval = request.args.get("interval", "1d")

    try:
        hist = yahoo_history_period(symbol, period=period, interval=interval)
        if hist is None or hist.empty:
            return jsonify({"error": "No data"}), 404

        data = {
            "dates": hist["Date"].tolist(),
            "open": hist["Open"].round(2).tolist(),
            "high": hist["High"].round(2).tolist(),
            "low": hist["Low"].round(2).tolist(),
            "close": hist["Close"].round(2).tolist(),
            "volume": hist["Volume"].tolist(),
        }
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ===================================================================
#  ENTRY POINT
# ===================================================================
if __name__ == "__main__":
    init_db()
    print("\n  StockPulse - Financial Analytics Platform")
    print("  Running at http://127.0.0.1:5000\n")
    app.run(debug=True, host="127.0.0.1", port=5000)
