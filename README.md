# StockPulse - Financial Analytics & Forecasting Platform

A professional, end-to-end stock market analytics and forecasting web application built with Flask, inspired by MSN Money's dark financial dashboard. Features real-time market data, interactive Plotly charts, LSTM-based price prediction, and news sentiment analysis.

---

## Features

### Live Market Data
- **Market Indices** — Real-time prices for NIFTY 50, SENSEX, S&P 500, NASDAQ, and Dow Jones
- **Top Gainers & Losers** — Auto-fetched from NIFTY 50 constituents
- **Stock Detail Pages** — Live quotes, candlestick charts, key statistics, and news for any stock
- **Global Search** — Search any stock by ticker symbol with autocomplete

### Watchlist
- **Personal Watchlist** — Add/remove stocks, stored per-user in SQLite
- **Real-time Quotes** — Watchlist shows live price, change %, volume, and market cap

### Dataset Management
- **Dataset Creation** — Fetch historical OHLCV data from Yahoo Finance (yFinance)
- **Dataset Samples** — View first/last/random rows, data types, and missing values

### Exploratory Data Analysis (EDA)
Interactive Plotly charts for:
- Closing Price Trend
- Open vs Close Price Comparison
- High-Low Price Range
- Trading Volume (color-coded)
- Price Distribution (Histogram)
- Boxplot Analysis
- Correlation Heatmap
- Rolling Mean & Volatility (MA20, MA50)
- Daily Returns
- Cumulative Returns

### Preprocessing Visualizations
- Missing Values Analysis
- Feature Selection by Variance
- Min-Max Normalization (Before vs After)
- Train-Test Split (80/20)
- Sequence Window Illustration
- Feature Scaling Comparison
- Data Distribution After Preprocessing

### Model Training
- **Train Model** — Build a fresh LSTM model from the current dataset (Keras 3.x compatible)
- **Configurable Epochs** — 5 to 100 epochs with real-time RMSE feedback
- **Auto-save** — Trained model and scaler saved for immediate prediction use

### AI Prediction & Sentiment
- **LSTM Neural Network** — Predicts stock closing price using a Keras model
- **News Sentiment Analysis** — Keyword-based scoring on recent headlines
- **Buy/Hold/Sell Signal** — Derived from sentiment score
- **Performance Metrics** — RMSE, MAPE, SMAPE, R², EVS, MDA with error distribution chart

### Authentication
- User registration and login with hashed passwords (SHA-256)
- Session-based authentication
- Per-user watchlist isolation

---

## Tech Stack

| Layer         | Technology                                |
|---------------|-------------------------------------------|
| Backend       | Python 3.11+, Flask, Flask-Caching        |
| Database      | SQLite3                                   |
| Market Data   | yFinance API                              |
| ML/DL         | TensorFlow/Keras, scikit-learn, joblib    |
| Charts        | Plotly.js (interactive)                   |
| Data Science  | pandas, NumPy                             |
| News Feed     | feedparser (Google News RSS)              |
| Frontend      | Custom CSS (MSN Money-inspired dark theme)|
| Icons         | Remix Icon                                |

---

## Project Structure

```
yFinance-Stock-DS-Flask/
├── README.md
├── HOW_IT_WORKS.md               # End-to-end explanation document
├── requirements.txt
├── src/
│   ├── app.py                      # Main Flask application
│   ├── users.db                    # SQLite database (auto-created)
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css           # Full custom dark theme CSS
│   │   ├── dataset.csv             # Generated dataset (after creation)
│   │   ├── proposed_model.keras    # Pre-trained LSTM model
│   │   ├── scaler.pkl              # Saved MinMaxScaler
│   │   └── graphs/                 # (legacy) static graph images
│   └── templates/
│       ├── masterpage.html         # Base layout (sidebar, topbar, search)
│       ├── login.html              # Login page
│       ├── register.html           # Registration page
│       ├── dashboard.html          # Main dashboard with indices & watchlist
│       ├── market.html             # Market overview (gainers/losers)
│       ├── watchlist.html          # Personal watchlist table
│       ├── stock_detail.html       # Stock detail page with chart & news
│       ├── dataset_creation.html   # Dataset download form
│       ├── dataset_samples.html    # Dataset inspection with tabs
│       ├── eda_chart.html          # Generic EDA/Preprocessing chart template
│       ├── train_model.html        # Model training interface
│       ├── prediction.html         # AI prediction & sentiment analysis
│       └── metrics.html            # Model performance metrics
```

---

## Setup & Installation

### Prerequisites
- Python 3.11 or 3.12
- pip (Python package manager)

### Steps

1. **Clone or navigate to the project directory:**
   ```bash
   cd yFinance-Stock-DS-Flask
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   - **Windows:**
     ```bash
     venv\Scripts\activate
     ```
   - **macOS/Linux:**
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the application:**
   ```bash
   cd src
   python app.py
   ```

6. **Open in browser:**
   ```
   http://127.0.0.1:5000
   ```

### Default Credentials
- **Username:** `admin`
- **Password:** `admin123`

---

## Usage Guide

### 1. Login
Open the app and sign in with the default credentials or register a new account.

### 2. Dashboard
The dashboard shows:
- Live market indices (NIFTY, SENSEX, S&P 500, etc.)
- Your personal watchlist
- Top gainers and losers from NIFTY 50
- Quick access cards to all features

### 3. Search & Stock Detail
- Use the top search bar to search any stock (e.g., `RELIANCE.NS`, `AAPL`)
- Click a result to view the stock detail page with:
  - Live price & change
  - Interactive candlestick chart (multiple time periods)
  - Key statistics (P/E, Market Cap, 52W High/Low, etc.)
  - Latest news headlines
  - Add/Remove from watchlist

### 4. Dataset Creation
- Navigate to Dataset > Dataset Creation
- Enter a stock symbol (e.g., `RELIANCE.NS`) and date range
- The app downloads OHLCV data from Yahoo Finance and saves it as CSV

### 5. Exploratory Data Analysis
- Navigate through EDA charts in the sidebar
- All charts are interactive (zoom, pan, hover for details)
- Covers price trends, volume, distributions, correlations, and returns

### 6. Preprocessing
- Visualize missing values, normalization, train-test split, and feature scaling
- Understand how data is prepared for the LSTM model

### 7. Prediction & Sentiment
- Runs the pre-trained LSTM model on the dataset
- Displays predicted vs actual price chart
- Shows RMSE, R², and MAPE metrics
- Performs news sentiment analysis with Buy/Hold/Sell signal

### 8. Performance Metrics
- Comprehensive evaluation: RMSE, MAPE, SMAPE, R², EVS, MDA
- Error distribution histogram
- Interpretation guide for each metric

---

## API Endpoints

| Endpoint                    | Method | Description                          |
|-----------------------------|--------|--------------------------------------|
| `/api/search?q=<query>`    | GET    | Search stocks by symbol/name         |
| `/api/watchlist/add`        | POST   | Add symbol to user's watchlist       |
| `/api/watchlist/remove`     | POST   | Remove symbol from user's watchlist  |
| `/api/chart/<symbol>`       | GET    | Get OHLCV chart data for a symbol    |

---

## Notes

- **Model Files:** If the pre-saved model fails to load (Keras 2.x/3.x incompatibility), use the **Train Model** page to build a fresh compatible model.
- **Detailed Docs:** See [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) for a complete end-to-end explanation of every module, data flow, and architecture.
- **Internet Required:** Live market data, stock quotes, and news require an active internet connection.
- **Indian Stocks:** Use `.NS` suffix for NSE and `.BO` for BSE (e.g., `RELIANCE.NS`, `TCS.BO`).
- **Caching:** Market data is cached for 5 minutes to reduce API calls.

---

## License

This project is for educational and academic purposes.

---

## Author

Built as a comprehensive stock market analytics and forecasting platform demonstrating full-stack development with Flask, machine learning with TensorFlow, and real-time financial data integration.
