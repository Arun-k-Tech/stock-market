from datetime import datetime

import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session
import sqlite3
import yfinance as yf

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker
import os
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import joblib

app = Flask(__name__)
app.secret_key = "secure_secret_key"

DB_NAME = "users.db"
DATASET_PATH = "static/dataset.csv"
GRAPH_DIR = "static/graphs"

import matplotlib.pyplot as plt

plt.rcParams.update({


    "figure.facecolor": "#020617",
    "figure.edgecolor": "#020617",


    "axes.facecolor": "#020617",
    "axes.edgecolor": "#94a3b8",
    "axes.labelcolor": "#ffffff",
    "axes.titlecolor": "#ffffff",

    "xtick.color": "#ffffff",
    "ytick.color": "#ffffff",

    "grid.color": "#1e293b",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,


    "text.color": "#ffffff",


    "lines.linewidth": 2,


    "savefig.facecolor": "#020617",
    "savefig.edgecolor": "#020617"
})

# -------------------------------
# DATABASE INITIALIZATION
# -------------------------------
def init_db():
    if not os.path.exists(DB_NAME):
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        """)

        # Default admin user
        cursor.execute(
            "INSERT INTO users (username, password) VALUES (?, ?)",
            ("admin", "admin123")
        )

        conn.commit()
        conn.close()
        print("SQLite DB created with default admin user.")

# -------------------------------
# LOGIN ROUTE
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password)
        )
        user = cursor.fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect(url_for("dashboard"))
        else:
            error = "Invalid username or password"

    return render_template("login.html", error=error,  time=datetime.now().timestamp())

# -------------------------------
# DASHBOARD (PROTECTED)
# -------------------------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html")



@app.route("/dataset-creation", methods=["GET", "POST"])
def dataset_creation():
    summary = None

    if request.method == "POST":
        symbol = request.form["symbol"]
        start_date = request.form["start_date"]
        end_date = request.form["end_date"]

        df = yf.download(symbol, start=start_date, end=end_date)

        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.reset_index(inplace=True)
            df = df[df["Date"].notna()]
            numeric_cols = ["Open", "High", "Low", "Close", "Volume"]

            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            df = df.dropna(subset=numeric_cols)

            df.reset_index(drop=True, inplace=True)
            df.to_csv("static/dataset.csv", index=False)

            with open("static/current_symbol.txt", "w") as f:
                f.write(symbol)

        summary = {
                "rows": df.shape[0],
                "columns": df.shape[1],
                "start": df["Date"].min().strftime("%Y-%m-%d"),
                "end": df["Date"].max().strftime("%Y-%m-%d")
            }

    return render_template("dataset_creation.html", summary=summary)

@app.route("/dataset-samples")
def dataset_samples():


    if not os.path.exists(DATASET_PATH):
        return render_template(
            "dataset_samples.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    first_10 = df.head(10).to_html(classes="table", index=False)
    last_10 = df.tail(10).to_html(classes="table", index=False)
    random_10 = df.sample(min(10, len(df))).to_html(classes="table", index=False)

    features = list(df.columns)
    missing_values = df.isnull().sum().to_dict()

    return render_template(
        "dataset_samples.html",
        first_10=first_10,
        last_10=last_10,
        random_10=random_10,
        features=features,
        missing_values=missing_values
    )



@app.route("/eda/closing-price")
def eda_closing_price():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "eda_closing_price.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    plt.figure(figsize=(10, 5))
    sns.lineplot(data=df, x="Date", y="Close")

    plt.title("Closing Price Over Time")
    plt.xlabel("Date")
    plt.ylabel("Closing Price")

    # Y-axis readability fix
    ax = plt.gca()
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    plt.xticks(rotation=45)
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "closing_price.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "eda_closing_price.html",
        graph_image="graphs/closing_price.png"
    )


@app.route("/eda/open-close")
def eda_open_close():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "eda_open_close.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    plt.figure(figsize=(10, 5))

    sns.lineplot(data=df, x="Date", y="Open", label="Open Price")
    sns.lineplot(data=df, x="Date", y="Close", label="Close Price")

    plt.title("Open vs Close Price Trend")
    plt.xlabel("Date")
    plt.ylabel("Price")

    # Y-axis readability fix
    ax = plt.gca()
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "open_vs_close.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "eda_open_close.html",
        graph_image="graphs/open_vs_close.png"
    )


@app.route("/eda/high-low")
def eda_high_low():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "eda_high_low.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    plt.figure(figsize=(10, 5))

    sns.lineplot(data=df, x="Date", y="High", label="High Price")
    sns.lineplot(data=df, x="Date", y="Low", label="Low Price")

    plt.title("High–Low Price Range Over Time")
    plt.xlabel("Date")
    plt.ylabel("Price")

    # Y-axis readability fix
    ax = plt.gca()
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "high_low_price.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "eda_high_low.html",
        graph_image="graphs/high_low_price.png"
    )


@app.route("/eda/volume")
def eda_volume():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "eda_volume.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    plt.figure(figsize=(10, 5))

    sns.lineplot(data=df, x="Date", y="Volume", color="tab:blue")

    plt.title("Trading Volume Over Time")
    plt.xlabel("Date")
    plt.ylabel("Volume")

    # Y-axis readability fix (large numbers)
    ax = plt.gca()
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    plt.xticks(rotation=45)
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "volume_over_time.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "eda_volume.html",
        graph_image="graphs/volume_over_time.png"
    )


@app.route("/eda/distribution")
def eda_distribution():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "eda_distribution.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    plt.figure(figsize=(8, 5))

    sns.histplot(df["Close"], bins=30, kde=True)

    plt.title("Price Distribution (Closing Price)")
    plt.xlabel("Closing Price")
    plt.ylabel("Frequency")

    # Improve X-axis readability
    ax = plt.gca()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "price_distribution.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "eda_distribution.html",
        graph_image="graphs/price_distribution.png"
    )


@app.route("/eda/boxplot")
def eda_boxplot():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "eda_boxplot.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    plt.figure(figsize=(6, 5))

    sns.boxplot(y=df["Close"])

    plt.title("Boxplot of Closing Price (Outlier Detection)")
    plt.ylabel("Closing Price")

    # Improve Y-axis readability
    ax = plt.gca()
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "closing_price_boxplot.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "eda_boxplot.html",
        graph_image="graphs/closing_price_boxplot.png"
    )


# ==============================
# EDA – Correlation Heatmap
# ==============================
@app.route("/eda/correlation")
def eda_correlation():

    if not os.path.exists(DATASET_PATH):
        return render_template("eda_correlation.html",
                               error="Dataset not found.")

    df = pd.read_csv(DATASET_PATH)

    # ✅ KEEP ONLY NUMERIC OHLCV
    numeric_df = df[["Open", "High", "Low", "Close", "Volume"]].apply(
        pd.to_numeric, errors="coerce"
    )

    corr = numeric_df.corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap (OHLCV)")
    plt.tight_layout()

    path = os.path.join(GRAPH_DIR, "correlation_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()

    return render_template("eda_correlation.html",
                           graph_image="graphs/correlation_heatmap.png")



# ==============================
# EDA – Rolling Mean & Volatility
# ==============================
@app.route("/eda/rolling-mean")
def eda_rolling_mean():

    if not os.path.exists(DATASET_PATH):
        return render_template("eda_rolling_mean.html",
                               error="Dataset not found.")

    df = pd.read_csv(DATASET_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    # ✅ ENSURE NUMERIC
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    df["RollingMean"] = df["Close"].rolling(window=20).mean()
    df["RollingStd"] = df["Close"].rolling(window=20).std()

    plt.figure(figsize=(10, 5))
    plt.plot(df["Date"], df["Close"], label="Close", alpha=0.4)
    plt.plot(df["Date"], df["RollingMean"], label="Rolling Mean (20)")
    plt.plot(df["Date"], df["RollingStd"], label="Volatility (Std)")

    plt.title("Rolling Mean & Volatility")
    plt.xlabel("Date")
    plt.ylabel("Price")

    ax = plt.gca()
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    path = os.path.join(GRAPH_DIR, "rolling_mean_volatility.png")
    plt.savefig(path, dpi=150)
    plt.close()

    return render_template("eda_rolling_mean.html",
                           graph_image="graphs/rolling_mean_volatility.png")



# ==============================
# EDA – Daily Returns
# ==============================
@app.route("/eda/daily-returns")
def eda_daily_returns():

    if not os.path.exists(DATASET_PATH):
        return render_template("eda_daily_returns.html",
                               error="Dataset not found.")

    df = pd.read_csv(DATASET_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    # ✅ ENSURE NUMERIC
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    df["DailyReturn"] = df["Close"].pct_change() * 100

    plt.figure(figsize=(10, 5))
    sns.lineplot(data=df, x="Date", y="DailyReturn")
    plt.axhline(0, linestyle="--", color="gray")

    plt.title("Daily Returns (%)")
    plt.xlabel("Date")
    plt.ylabel("Return (%)")

    plt.xticks(rotation=45)
    plt.tight_layout()

    path = os.path.join(GRAPH_DIR, "daily_returns.png")
    plt.savefig(path, dpi=150)
    plt.close()

    return render_template("eda_daily_returns.html",
                           graph_image="graphs/daily_returns.png")


# ==============================
# EDA – Cumulative Returns
# ==============================
@app.route("/eda/cumulative-returns")
def eda_cumulative_returns():

    if not os.path.exists(DATASET_PATH):
        return render_template("eda_cumulative_returns.html",
                               error="Dataset not found.")

    df = pd.read_csv(DATASET_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    # ✅ ENSURE NUMERIC
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    df["CumulativeReturn"] = (1 + df["Close"].pct_change()).cumprod() - 1

    plt.figure(figsize=(10, 5))
    sns.lineplot(data=df, x="Date", y="CumulativeReturn")

    plt.title("Cumulative Returns")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")

    plt.xticks(rotation=45)
    plt.tight_layout()

    path = os.path.join(GRAPH_DIR, "cumulative_returns.png")
    plt.savefig(path, dpi=150)
    plt.close()

    return render_template("eda_cumulative_returns.html",
                           graph_image="graphs/cumulative_returns.png")


# ---------------- PREPROCESSING ----------------
@app.route("/prep/missing-values")
def preprocessing_missing():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "preprocessing_missing.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    # Missing value count
    missing = df.isnull().sum()

    plt.figure(figsize=(8, 4))
    sns.barplot(x=missing.index, y=missing.values)
    plt.title("Missing Values per Feature")
    plt.xlabel("Features")
    plt.ylabel("Missing Count")
    plt.xticks(rotation=45)
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "missing_values.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "preprocessing_missing.html",
        graph_image="graphs/missing_values.png"
    )

@app.route("/prep/normalization")
def preprocessing_normalization():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "preprocessing_normalization.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    # Convert Close price to numeric safely
    close = pd.to_numeric(df["Close"], errors="coerce")

    # Min–Max Normalization
    close_norm = (close - close.min()) / (close.max() - close.min())

    plt.figure(figsize=(9, 4))
    plt.plot(close, label="Before Normalization", alpha=0.6)
    plt.plot(close_norm, label="After Normalization")
    plt.title("Before vs After Normalization (Min–Max)")
    plt.xlabel("Time Index")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "normalization_comparison.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "preprocessing_normalization.html",
        graph_image="graphs/normalization_comparison.png"
    )

@app.route("/prep/sequence-window")
def preprocessing_sequence_window():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "preprocessing_sequence_window.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    # Ensure numeric Close values
    close = pd.to_numeric(df["Close"], errors="coerce").dropna().reset_index(drop=True)

    window_size = 20
    start_idx = 10
    end_idx = start_idx + window_size

    plt.figure(figsize=(10, 4))
    plt.plot(close, label="Time Series (Close Price)", alpha=0.5)

    # Highlight sequence window
    plt.axvspan(start_idx, end_idx, color="orange", alpha=0.3,
                label=f"Sequence Window (size={window_size})")

    plt.title("Sequence Window Illustration")
    plt.xlabel("Time Index")
    plt.ylabel("Closing Price")
    plt.legend()
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "sequence_window.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "preprocessing_sequence_window.html",
        graph_image="graphs/sequence_window.png"
    )
@app.route("/prep/scaling")
def prep_scaling():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "prep_scaling.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    # Select numeric features safely
    features = ["Open", "High", "Low", "Close", "Volume"]
    numeric_df = df[features].apply(pd.to_numeric, errors="coerce")

    # Min–Max Scaling
    scaled_df = (numeric_df - numeric_df.min()) / (numeric_df.max() - numeric_df.min())

    plt.figure(figsize=(10, 4))

    # Plot original Close vs scaled Close
    plt.plot(numeric_df["Close"], label="Original Close", alpha=0.5)
    plt.plot(scaled_df["Close"], label="Scaled Close")

    plt.title("Feature Scaling Comparison (Min–Max)")
    plt.xlabel("Time Index")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "feature_scaling_comparison.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "prep_scaling.html",
        graph_image="graphs/feature_scaling_comparison.png"
    )

@app.route("/prep/distribution")
def prep_distribution():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "prep_distribution.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    # Convert Close to numeric safely
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()

    # Min–Max Scaling
    close_scaled = (close - close.min()) / (close.max() - close.min())

    plt.figure(figsize=(6, 4))
    sns.histplot(close_scaled, bins=30, kde=True)

    plt.title("Data Distribution After Preprocessing")
    plt.xlabel("Scaled Closing Price")
    plt.ylabel("Frequency")
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "distribution_after_preprocessing.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "prep_distribution.html",
        graph_image="graphs/distribution_after_preprocessing.png"
    )


@app.route("/prep/feature-selection")
def preprocessing_feature():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "preprocessing_feature.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    # Select numeric OHLCV features only
    features = ["Open", "High", "Low", "Close", "Volume"]
    numeric_df = df[features].apply(pd.to_numeric, errors="coerce")

    # Variance as a simple feature-importance indicator
    variances = numeric_df.var()

    plt.figure(figsize=(7, 4))
    sns.barplot(x=variances.index, y=variances.values)
    plt.title("Feature Selection using Variance")
    plt.xlabel("Features")
    plt.ylabel("Variance")
    plt.xticks(rotation=30)
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "feature_selection_variance.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "preprocessing_feature.html",
        graph_image="graphs/feature_selection_variance.png"
    )





@app.route("/prep/train-test-split")
def preprocessing_train_test_split():

    if not os.path.exists(DATASET_PATH):
        return render_template(
            "preprocessing_train_test_split.html",
            error="Dataset not found. Please create the dataset first."
        )

    df = pd.read_csv(DATASET_PATH)

    # Ensure Date & Close are usable
    df["Date"] = pd.to_datetime(df["Date"])
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    # Drop rows with missing Close values
    df = df.dropna(subset=["Close"])

    # Time-based split (80/20)
    split_index = int(len(df) * 0.8)

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    plt.figure(figsize=(10, 4))
    plt.plot(train["Date"], train["Close"], label="Training Data")
    plt.plot(test["Date"], test["Close"], label="Testing Data")

    plt.title("Train–Test Data Split (80% / 20%)")
    plt.xlabel("Date")
    plt.ylabel("Closing Price")

    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    graph_path = os.path.join(GRAPH_DIR, "train_test_split.png")
    plt.savefig(graph_path, dpi=150)
    plt.close()

    return render_template(
        "preprocessing_train_test_split.html",
        graph_image="graphs/train_test_split.png"
    )


MODEL_PATH = "static/proposed_model.keras"
SCALER_PATH = "static/scaler.pkl"

model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

def get_symbol():
    try:
        with open("static/current_symbol.txt", "r") as f:
            return f.read().strip()
    except:
        return "AAPL"

@app.route("/prediction1")
def prediction1():
    df = pd.read_csv("static/dataset.csv")
    data = df[["Close"]].astype(float)
    scaled_data = scaler.transform(data)
    WINDOW = 30
    X, y = [], []

    for i in range(WINDOW, len(scaled_data)):
        X.append(scaled_data[i-WINDOW:i])
        y.append(scaled_data[i])
    X = np.array(X)
    y = np.array(y)
    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]
    pred = model.predict(X_test)
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1))
    pred_inv = scaler.inverse_transform(pred)
    plt.figure(figsize=(10,4))
    plt.plot(y_test_inv, label="Actual")
    plt.plot(pred_inv, label="Predicted")
    plt.title("Proposed Model: Predicted vs Actual Price")
    plt.legend()
    plt.tight_layout()

    graph_path = "static/graphs/prediction.png"
    plt.savefig(graph_path)
    plt.close()

    return render_template(
        "prediction.html",
        graph_image="graphs/prediction.png"
    )
import numpy as np
import yfinance as yf
from transformers import pipeline
import torch
import urllib.parse
import feedparser
@app.route("/prediction2")
def prediction2():


    print("Prediction called")
    # ---------------- DATA ----------------
    df = pd.read_csv("static/dataset.csv")
    data = df[["Close"]].astype(float)

    scaled_data = scaler.transform(data)

    WINDOW = 30
    X, y = [], []

    for i in range(WINDOW, len(scaled_data)):
        X.append(scaled_data[i-WINDOW:i])
        y.append(scaled_data[i])

    X = np.array(X)
    y = np.array(y)

    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]

    pred = model.predict(X_test)

    y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1))
    pred_inv = scaler.inverse_transform(pred)

    plt.figure(figsize=(10,4))
    plt.plot(y_test_inv, label="Actual")
    plt.plot(pred_inv, label="Predicted")
    plt.title("Proposed Model: Predicted vs Actual Price")
    plt.legend()
    plt.tight_layout()

    graph_path = "static/graphs/prediction.png"
    plt.savefig(graph_path)
    plt.close()

    # ---------------- SYMBOL ----------------
    symbol = get_symbol()

    # ---------------- NEWS ----------------
    ticker = yf.Ticker(symbol)
    news_data = ticker.news
    print("news_data", news_data)
    headlines = []
    for item in news_data[:5]:
        headlines.append(item.get("title"))

    # ---------------- SENTIMENT ----------------
    sentiment_pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")

    scores = []
    for text in headlines:
        result = sentiment_pipeline(text)[0]["label"]

        if result == "positive":
            scores.append(1)
        elif result == "negative":
            scores.append(-1)
        else:
            scores.append(0)

    if len(scores) > 0:
        sentiment_score = sum(scores) / len(scores)
    else:
        sentiment_score = 0

    # ---------------- DECISION ----------------
    if sentiment_score > 0.2:
        direction = "UP 📈"
        sentiment_label = "Positive"
    elif sentiment_score < -0.2:
        direction = "DOWN 📉"
        sentiment_label = "Negative"
    else:
        direction = "SAME ➖"
        sentiment_label = "Neutral"

    return render_template(
        "prediction.html",
        graph_image="graphs/prediction.png",
        headlines=headlines,
        sentiment_score=round(sentiment_score, 3),
        sentiment_label=sentiment_label,
        direction=direction,
        symbol=symbol
    )

@app.route("/prediction")
def prediction():
    df = pd.read_csv("static/dataset.csv")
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

    pred = model.predict(X_test)

    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
    pred_inv = scaler.inverse_transform(pred)

    plt.figure(figsize=(10, 4))
    plt.plot(y_test_inv, label="Actual")
    plt.plot(pred_inv, label="Predicted")
    plt.title("Proposed Model: Predicted vs Actual Price")
    plt.legend()
    plt.tight_layout()

    graph_path = "static/graphs/prediction.png"
    plt.savefig(graph_path)
    plt.close()

    # ---------------- SYMBOL ----------------
    symbol = get_symbol()

    # ---------------- NEWS (PRIMARY: yFinance) ----------------
    headlines = []

    try:
        ticker = yf.Ticker(symbol)
        news_data = ticker.news

        if news_data:
            for item in news_data[:5]:
                title = item.get("title")
                if title and isinstance(title, str) and title.strip():
                    headlines.append(title.strip())
    except:
        pass
    print("yfinance headlines", headlines)
    # ---------------- FALLBACK: GOOGLE NEWS ----------------
    if len(headlines) == 0:
        try:

            query = urllib.parse.quote(symbol + " stock")
            url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
            print("url",url)
            feed = feedparser.parse(url)

            for entry in feed.entries[:5]:
                title = entry.title
                if title and title.strip():
                    headlines.append(title.strip())
        except Exception as e:
            print("Google News Error:", e)

    # ---------------- SENTIMENT ----------------
    sentiment_pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")

    scores = []

    for text in headlines:
        try:
            result = sentiment_pipeline(text)[0]["label"]

            if result.lower() == "positive":
                scores.append(1)
            elif result.lower() == "negative":
                scores.append(-1)
            else:
                scores.append(0)

        except:
            continue

    # ---------------- FINAL DECISION ----------------
    if len(headlines) == 0:
        headlines = ["No recent news available"]
        sentiment_score = 0
        sentiment_label = "Neutral"
        direction = "SAME ➖"

    else:
        sentiment_score = sum(scores) / len(scores) if scores else 0

        if sentiment_score > 0.2:
            direction = "UP 📈"
            sentiment_label = "Positive"
        elif sentiment_score < -0.2:
            direction = "DOWN 📉"
            sentiment_label = "Negative"
        else:
            direction = "SAME ➖"
            sentiment_label = "Neutral"

    return render_template(
        "prediction.html",
        graph_image="graphs/prediction.png",
        headlines=headlines,
        sentiment_score=round(sentiment_score, 3),
        sentiment_label=sentiment_label,
        direction=direction,
        symbol=symbol
    )

@app.route("/metrics/mape")
def mape_metric():
    import numpy as np

    # Load dataset
    df = pd.read_csv("static/dataset.csv")
    data = df[["Close"]].astype(float)

    # Scale
    scaled_data = scaler.transform(data)

    WINDOW = 30
    X, y = [], []

    for i in range(WINDOW, len(scaled_data)):
        X.append(scaled_data[i-WINDOW:i])
        y.append(scaled_data[i])

    X = np.array(X)
    y = np.array(y)

    # Split
    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]

    # Prediction
    pred = model.predict(X_test)

    # Inverse scaling
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1))
    pred_inv = scaler.inverse_transform(pred)

    # MAPE
    epsilon = 1e-10
    mape = np.mean(np.abs((y_test_inv - pred_inv) / (y_test_inv + epsilon))) * 100

    return render_template("mape.html", mape=round(mape, 4))

@app.route("/metrics/smape")
def smape_metric():
    import numpy as np

    df = pd.read_csv("static/dataset.csv")
    data = df[["Close"]].astype(float)

    scaled_data = scaler.transform(data)

    WINDOW = 30
    X, y = [], []

    for i in range(WINDOW, len(scaled_data)):
        X.append(scaled_data[i-WINDOW:i])
        y.append(scaled_data[i])

    X = np.array(X)
    y = np.array(y)

    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]

    pred = model.predict(X_test)

    y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1))
    pred_inv = scaler.inverse_transform(pred)

    epsilon = 1e-10
    smape = 100 * np.mean(
        np.abs(pred_inv - y_test_inv) /
        ((np.abs(y_test_inv) + np.abs(pred_inv)) / 2 + epsilon)
    )

    return render_template("smape.html", smape=round(smape, 4))


@app.route("/metrics/mda")
def mda_metric():
    import numpy as np

    df = pd.read_csv("static/dataset.csv")
    data = df[["Close"]].astype(float)

    scaled_data = scaler.transform(data)

    WINDOW = 30
    X, y = [], []

    for i in range(WINDOW, len(scaled_data)):
        X.append(scaled_data[i-WINDOW:i])
        y.append(scaled_data[i])

    X = np.array(X)
    y = np.array(y)

    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]

    pred = model.predict(X_test)

    y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1))
    pred_inv = scaler.inverse_transform(pred)

    direction_true = np.sign(y_test_inv[1:] - y_test_inv[:-1])
    direction_pred = np.sign(pred_inv[1:] - pred_inv[:-1])

    mda = np.mean(direction_true == direction_pred)

    return render_template("mda.html", mda=round(mda, 4))


@app.route("/metrics/evs")
def evs_metric():
    import numpy as np

    df = pd.read_csv("static/dataset.csv")
    data = df[["Close"]].astype(float)

    scaled_data = scaler.transform(data)

    WINDOW = 30
    X, y = [], []

    for i in range(WINDOW, len(scaled_data)):
        X.append(scaled_data[i-WINDOW:i])
        y.append(scaled_data[i])

    X = np.array(X)
    y = np.array(y)

    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]

    pred = model.predict(X_test)

    y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1))
    pred_inv = scaler.inverse_transform(pred)

    epsilon = 1e-10
    evs = 1 - np.var(y_test_inv - pred_inv) / (np.var(y_test_inv) + epsilon)

    return render_template("evs.html", evs=round(evs, 4))



@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# -------------------------------
if __name__ == "__main__":
    init_db()
    app.run(debug=True)
