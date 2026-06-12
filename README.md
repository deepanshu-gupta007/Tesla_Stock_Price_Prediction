# 📈 Tesla Stock Price Prediction

<div align="center">

> ### **Data Science with AI Internship @ Labmentix** · Project 5 of the Portfolio Series

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Internship](https://img.shields.io/badge/Internship-Labmentix-0A66C2?style=flat)](https://www.labmentix.in)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat)]()

</div>

---

## 🏢 About the Organisation

**[Labmentix](https://www.labmentix.in)** is an **ISO 9001:2015 certified** ed-tech and industry training organisation headquartered in **Bengaluru, Karnataka (560029)**. Founded by **Swaraj Phatangade**, Labmentix bridges the gap between academic theory and industry-ready data science practice by immersing interns in real-world, production-grade problem statements from day one.

| Detail | Info |
|---|---|
| 🏙️ **Location** | Bengaluru, Karnataka 560029 |
| 🌐 **Website** | [www.labmentix.in](https://www.labmentix.in) |
| 🏅 **Certification** | ISO 9001:2015 |
| 👤 **Founder & CEO** | Swaraj Phatangade |
| 💼 **Internship Role** | Data Science with AI Intern |
| 📅 **Duration** | 15 Mar 2026 → 15 Jun 2026 (3 Months) |
| 👨‍💻 **Intern** | Deepanshu Gupta |

---

## 📌 Project Overview

This project builds a complete **deep learning pipeline for time-series forecasting** of Tesla (TSLA) stock prices using historical OHLCV data spanning June 2010 to February 2020 (2,416 trading days). Two recurrent neural network architectures — **SimpleRNN** and **LSTM** — are implemented from scratch in **PyTorch**, trained and evaluated across three forecast horizons, and deployed as an interactive **Streamlit** web application.

| Attribute | Detail |
|---|---|
| 📦 **Dataset** | TSLA.csv — 2,416 trading days (Jun 2010 – Feb 2020) |
| 🎯 **Target Variable** | Adjusted Closing Price (`Adj Close`) |
| 🧠 **Models** | SimpleRNN · LSTM · Tuned LSTM (GridSearch) |
| ⏱️ **Forecast Horizons** | 1-Day · 5-Day · 10-Day |
| 📊 **Project Type** | Sequential Time-Series Regression / Deep Learning |
| 🚀 **Deployment** | Streamlit web application with live inference |
| 💻 **Framework** | PyTorch (custom `nn.Module` subclasses) |

---

## 🗂️ Repository Structure

```
Tesla_Stock_Price_Prediction/
│
├── Tesla_Stock_Price_Prediction.docx            # Project brief & problem statement
├── Tesla_Stock_Price_Prediction_Report.docx     # Project report for the submission
├── README.md
│
└── Development/
    ├── Development_Code.ipynb                   # Main annotated Jupyter Notebook (13 sections)
    ├── Streamlit_Code.py                        # Streamlit inference & training application
    ├── TSLA.xlsx                                # Tesla OHLCV dataset (2010–2020)
    ├── tsla_lstm_1d.pth                         # LSTM state dict — 1-day horizon
    ├── tsla_lstm_5d.pth                         # LSTM state dict — 5-day horizon
    ├── tsla_lstm_10d.pth                        # LSTM state dict — 10-day horizon
    ├── tsla_lstm_tuned.pth                      # Best LSTM state dict from GridSearch
    ├── tsla_rnn_1d.pth                          # SimpleRNN state dict — 1-day horizon
    ├── tsla_rnn_5d.pth                          # SimpleRNN state dict — 5-day horizon
    ├── tsla_rnn_10d.pth                         # SimpleRNN state dict — 10-day horizon
    └── tsla_scaler.pkl                          # Fitted MinMaxScaler for inference
```

---

## 🔬 Project Pipeline

The notebook follows a structured **13-section deep learning pipeline**.

---

### Section 1 · 📦 Import Libraries

A unified import block consolidates the full stack for reproducibility and a clean environment setup.

- **Core stack** — NumPy, Pandas, Matplotlib, Seaborn, SciPy for data manipulation and visualisation
- **PyTorch** — Full DL stack (`torch`, `torch.nn`, `torch.utils.data`) with CUDA GPU support via `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`
- **Scikit-learn** — `MinMaxScaler` for normalisation; MSE, MAE, MAPE for evaluation
- **Statsmodels** — `plot_acf`, `plot_pacf`, `seasonal_decompose` for time-series structure analysis
- **Reproducibility** — Global `SEED=42` + `torch.manual_seed(42)` ensures deterministic results

---

### Section 2 · 📂 Load & Understand the Dataset

| Step | Detail |
|---|---|
| Source | `TSLA.csv` — 2,416 rows × 7 columns |
| Columns | `Date`, `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume` |
| Date Parsing | `pd.to_datetime()` → set as `DatetimeIndex`, sorted ascending |
| Date Range | 2010-06-29 → 2020-02-03 |
| Missing Values | Zero — no imputation required |
| Price Range | `Adj Close` spans $16.06 (IPO era) → $867.99 (Feb 2020 peak) |

---

### Section 3 · 📊 Exploratory Data Analysis (EDA)

Following the **UBM Rule**: Univariate → Bivariate → Multivariate.

#### Part A — Univariate Analysis

| # | Chart | Type | Key Insight |
|---|---|---|---|
| 1 | Full Closing Price History | Area Line Chart | Massive growth from ~$16 to $800+; exponential surge from 2019 onward — confirms non-stationarity |
| 2 | Distribution of Closing Price | Histogram + Q-Q Plot | Right-skewed with fat tail; normality rejected — MinMax scaling is essential before modelling |
| 3 | Daily Trading Volume | Bar Chart | Highly right-skewed; rare volume spikes >40M shares signal price inflection points |
| 4 | Yearly Box Plots | Box Plot per Year | Flat 2013–2018; explosive interquartile range expansion in 2019–2020 |
| 5 | Monthly Average Closing Price | Bar Chart | No strong monthly seasonality — price driven by macro/news, not calendar cycles |

#### Part B — Bivariate Analysis

| # | Chart | Type | Key Insight |
|---|---|---|---|
| 6 | High–Low Spread vs Close | Dual Axis Line | Intra-day range widens dramatically in 2019–2020, confirming high-volatility regime |
| 7 | Close vs Volume Scatter | Scatter (coloured by year) | Weak positive correlation (Pearson ~0.2); volume alone is not a reliable predictor |
| 8 | Open vs Close | Scatter + Identity Line | Near-perfect linear relationship (r > 0.999); overnight gap risk is low for TSLA |
| 9 | Rolling Moving Averages | Overlay Line Chart | MA-30/90/200 reveal golden cross patterns during 2013 and 2020 bull runs |
| 10 | Daily Returns Distribution | Histogram + Time Series | Roughly normal with fat tails (leptokurtic); standard VaR models underestimate extreme losses |

#### Part C — Multivariate Analysis

| # | Chart | Type | Key Insight |
|---|---|---|---|
| 11 | Feature Correlation Heatmap | Annotated Heatmap | OHLC features are highly collinear (>0.99); `Adj Close` alone suffices as the model target |
| 12 | Candlestick Chart (last 6 months) | Candlestick | Industry-standard OHLC view reveals the steep 2019–2020 rally with consecutive bullish candles |
| 13 | Bollinger Bands | Triple Line Chart | Price breaks upper band repeatedly in 2020 — signal of persistent upward momentum |
| 14 | Rolling 30-day Volatility | Dual Axis Line | Volatility regimes shift dramatically; quiet 2016–2017 followed by turbulent 2019–2020 |
| 15 | Annual Returns Bar Chart | Bar Chart | 2013 (+344%) and 2019 (+26%) are standout years; 2016 and 2019 show negative/neutral phases |
| 16 | Pair Plot | Seaborn PairGrid | Confirms multicollinearity cluster among OHLC features; Volume is the lone outlier |
| 17–18 | ACF / PACF of Price & Returns | Correlograms | Price ACF decays slowly (non-stationary); returns ACF cuts off sharply (near white-noise) |
| 19 | Seasonal Decomposition | 4-Panel Decomposition | Weak seasonal component; trend dominates, confirming sequential DL is the right approach |
| 20 | Monthly Return Heatmap | Calendar Heatmap | No consistent monthly pattern; reinforces model-agnostic data-driven forecasting |

---

### Section 4 · 🛠️ Data Preprocessing

#### 4.1 Feature Selection & Missing Value Handling

- **Target column:** `Adj Close` — accounts for stock splits and dividends; the most accurate historical price representation
- **Missing values:** None detected across all 2,416 rows; no imputation needed
- **Time component consideration:** If gaps existed, forward-fill (`ffill`) would be preferred over mean imputation to preserve temporal continuity — interpolating across weekends or holidays would introduce look-ahead bias

#### 4.2 Train / Test Split & MinMax Scaling

| Parameter | Value |
|---|---|
| Train ratio | 80% (≈1,932 rows) |
| Test ratio | 20% (≈484 rows) |
| Scaler | `MinMaxScaler` fitted on **train set only** — prevents data leakage |
| Scale range | [0, 1] |

> The scaler is fitted exclusively on training data and then applied to the test set — a critical design choice that mirrors production inference conditions.

#### 4.3 Sequence Construction & DataLoader

- **Look-back window:** `LOOK_BACK = 60` trading days (≈3 months of market history)
- **Sequence logic:** For each position `i`, the input is days `[i : i+60]` and the target is day `i + 60 + horizon − 1`
- **Horizons:** Three separate `(X, y)` pairs built — 1-day, 5-day, 10-day
- **PyTorch pipeline:** Custom `StockDataset(Dataset)` wrapping sequences as `float32` tensors → `DataLoader` with `batch_size=32` and `shuffle=True`
- **Test overlap:** Test sequences are built from `train_scaled[-60:]` concatenated with `test_scaled` — ensures no gap at the train/test boundary

---

### Section 5 · 🤖 Model Architecture

Two custom `nn.Module` subclasses are implemented from scratch — no Keras wrappers.

**SimpleRNN**

```
Input  (batch, 60, 1)
  → RNN Layer 1  (units=64, tanh, batch_first=True)
  → Dropout (p=0.2)
  → RNN Layer 2  (units=64, tanh)
  → Dropout (p=0.2)
  → Linear (64 → 1)
Output (batch,) — predicted scaled price
```

**LSTM**

```
Input  (batch, 60, 1)
  → LSTM Layer 1  (units=64, batch_first=True)
  → Dropout (p=0.2)
  → LSTM Layer 2  (units=64)
  → Dropout (p=0.2)
  → Linear (64 → 1)
Output (batch,) — predicted scaled price
```

Both architectures extract the **last hidden state** (`out[:, -1, :]`) from the final RNN/LSTM layer before the Dense head — a standard sequence-to-one regression pattern.

---

### Section 6 · 🏋️ Training Loop

A single reusable `train_model()` function handles both architectures with identical training mechanics.

| Component | Configuration |
|---|---|
| Loss Function | `nn.MSELoss()` — minimises squared prediction error |
| Optimizer | `Adam` — adaptive learning rate, robust to sparse gradients |
| LR Scheduler | `ReduceLROnPlateau` — factor=0.5, patience=5, min_lr=1e-6 |
| Gradient Clipping | `clip_grad_norm_(max_norm=1.0)` — prevents SimpleRNN exploding gradients |
| Early Stopping | Custom patience counter — training halts when loss stagnates |
| Best-Weight Restore | `copy.deepcopy(model.state_dict())` — returns the lowest-loss checkpoint |
| Epochs | Max 100 per model (early stopping typically triggers at 30–60) |

---

### Section 7 · 📏 Evaluation Helpers

A shared `evaluate()` function inverse-transforms both predictions and ground truth back to USD before computing metrics, ensuring human-interpretable results.

| Metric | Formula | Unit |
|---|---|---|
| **MSE** | mean((ŷ − y)²) | USD² |
| **RMSE** | √MSE | USD |
| **MAE** | mean(\|ŷ − y\|) | USD |
| **MAPE** | mean(\|ŷ − y\| / y) × 100 | % |

`plot_predictions()` overlays actual vs. predicted prices. `plot_loss()` renders the training loss curve per model.

---

### Section 8 · 🔵 SimpleRNN — Training & Evaluation

Three separate `SimpleRNNModel(units=64, dropout=0.2)` instances trained — one per forecast horizon.

| Model | Horizon | Loader |
|---|---|---|
| `rnn_1d_model` | 1 Day | `loader_1d` |
| `rnn_5d_model` | 5 Days | `loader_5d` |
| `rnn_10d_model` | 10 Days | `loader_10d` |

Each produces: training loss curve + actual-vs-predicted plot + MSE / RMSE / MAE / MAPE metrics.

---

### Section 9 · 🟠 LSTM — Training & Evaluation

Three separate `LSTMModel(units=64, dropout=0.2)` instances trained across the same three horizons.

| Model | Horizon | Loader |
|---|---|---|
| `lstm_1d_model` | 1 Day | `loader_1d` |
| `lstm_5d_model` | 5 Days | `loader_5d` |
| `lstm_10d_model` | 10 Days | `loader_10d` |

LSTM consistently achieves lower RMSE/MAPE than SimpleRNN due to its gated cell state preserving long-range sequential dependencies that plain RNN hidden states cannot hold across 60 time steps.

---

### Section 10 · 🔧 Hyperparameter Tuning (GridSearch with PyTorch)

A manual grid search is implemented — **no sklearn wrappers** are used for model fitting — ensuring PyTorch-native training mechanics are preserved throughout.

**Grid:**

| Hyperparameter | Values Searched |
|---|---|
| `units` | [32, 64] |
| `dropout` | [0.1, 0.2] |
| `learning_rate` | [1e-3, 5e-4] |
| Total combinations | 8 |

**Cross-validation strategy:** `TimeSeriesSplit(n_splits=3)` — temporal ordering is strictly preserved; no future data leaks into validation folds. Total fits: 8 combinations × 3 folds = **24 training runs**.

The best parameter set is selected by lowest mean CV MSE and used to retrain the LSTM on the full training set (`best_lstm`), producing a final tuned model for comparison.

---

### Section 11 · 📊 Model Comparison

All 7 model-horizon combinations (3 RNN + 3 LSTM + 1 Tuned LSTM) are aggregated into a single results `DataFrame` and compared visually.

| Chart | Type | Detail |
|---|---|---|
| Metrics Table | DataFrame | MSE, RMSE, MAE, MAPE for all 7 models side-by-side |
| RMSE Bar Chart | Grouped Bar | Blue = SimpleRNN, Orange = LSTM, Green = Tuned LSTM |
| MAPE Bar Chart | Grouped Bar | Error expressed as percentage — normalised across all price regimes |
| Overlay Plot | 3-panel Line Chart | Actual vs RNN vs LSTM across all three horizons simultaneously |
| Training Loss Comparison | Overlay Line Chart | Convergence speed and stability: SimpleRNN 1-day vs LSTM 1-day vs Tuned LSTM |

---

### Section 12 · 💾 Save Models & Scaler

All trained artefacts are persisted to disk for downstream Streamlit inference.

| File | Contents |
|---|---|
| `tsla_scaler.pkl` | Fitted `MinMaxScaler` — required to inverse-transform predictions back to USD |
| `tsla_rnn_1d.pth` | SimpleRNN state dict — 1-day horizon |
| `tsla_rnn_5d.pth` | SimpleRNN state dict — 5-day horizon |
| `tsla_rnn_10d.pth` | SimpleRNN state dict — 10-day horizon |
| `tsla_lstm_1d.pth` | LSTM state dict — 1-day horizon |
| `tsla_lstm_5d.pth` | LSTM state dict — 5-day horizon |
| `tsla_lstm_10d.pth` | LSTM state dict — 10-day horizon |
| `tsla_lstm_tuned.pth` | Best LSTM state dict from GridSearch — used for live Streamlit inference |

Loading pattern for inference:
```python
import torch, joblib
scaler = joblib.load('tsla_scaler.pkl')
model  = LSTMModel(units=64, dropout=0.2)
model.load_state_dict(torch.load('tsla_lstm_tuned.pth', map_location='cpu'))
model.eval()
```

---

### Section 13 · 💡 Insights & Conclusion

#### Key Findings

| Aspect | Observation |
|---|---|
| **LSTM > SimpleRNN** | LSTM consistently achieves lower RMSE/MAPE across all horizons due to its gated cell state capturing long-range dependencies that SimpleRNN's single hidden state cannot maintain through 60 time steps |
| **Short horizons easier** | 1-day predictions outperform 5-day and 10-day across both architectures — uncertainty compounds over longer horizons |
| **Gradient clipping essential** | SimpleRNN is prone to exploding gradients; `clip_grad_norm_(max_norm=1.0)` is critical for stable training |
| **ReduceLROnPlateau** | Adaptive LR decay significantly improved late-epoch convergence for both architectures |
| **TimeSeriesSplit integrity** | Using `TimeSeriesSplit` in GridSearch — not standard `KFold` — is a non-negotiable requirement for sequential data; look-ahead bias would otherwise inflate CV scores |
| **MinMax over Standardisation** | Prices are bounded and non-negative; MinMax [0,1] scaling is more appropriate than z-score for this domain |

#### Limitations

1. **Univariate input** — only `Adj Close`; adding `Volume`, RSI, MACD could improve prediction accuracy
2. **No exogenous features** — news sentiment, macroeconomic indicators (interest rates, inflation) excluded
3. **Static look-back window** — adaptive window length could better capture changing market regimes
4. **Point predictions only** — no confidence intervals or uncertainty quantification around forecasts

#### Suggested Improvements

- Add **NLP sentiment signals** from Twitter/Reddit/news as auxiliary input features
- Explore **GRU**, **Temporal Convolutional Networks (TCN)**, or **Transformer** architectures
- Implement **Monte Carlo Dropout** to generate probabilistic forecast bands
- Use **walk-forward validation** for production-grade backtesting
- Integrate **live data** via `yfinance` for real-time inference in the Streamlit app

---

## 🌐 Streamlit Application

A fully interactive multi-page web application (`app.py`) built to cover every deliverable aspect of the project — from EDA to live inference.

### App Pages

| Page | Content |
|---|---|
| 🏠 **Home** | Dataset overview, full Adj Close history chart, key metrics, navigation guide |
| 📊 **EDA** | 15+ interactive visualisations following the UBM rule — distributions, MAs, volatility, heatmaps, rolling returns |
| 🤖 **Train Models** | Live model training with real-time progress bars; inline loss curves and actual vs. predicted plots per horizon |
| 📈 **Compare Models** | Full metrics table with colour-coded best values, RMSE/MAPE bar charts, multi-model prediction overlays, training loss comparison |
| 🔮 **Live Prediction** | Forecast from configurable recent prices with bullish/bearish/neutral trend signal + test-set backtest |

### Configurable Sidebar (No Code Editing Required)

| Parameter | Default | Range / Options |
|---|---|---|
| Look-Back Window | 60 days | 10 – 120 |
| RNN / LSTM Units | 64 | 32, 64, 128 |
| Dropout Rate | 0.2 | 0.0 – 0.5 |
| Learning Rate | 0.001 | 1e-4, 5e-4, 1e-3, 2e-3 |
| Max Epochs | 80 | 20 – 200 |
| Early-Stop Patience | 10 | 5 – 30 |
| Train Split | 80% | 60 – 90% |
| Batch Size | 32 | 16, 32, 64 |

### Key App Features

| Feature | Description |
|---|---|
| CSV Upload | Drag & drop a custom TSLA (or any stock) CSV to replace the built-in dataset |
| Multi-horizon Training | Train on 1-day, 5-day, and 10-day horizons simultaneously in one click |
| Session State | Trained models and results persist in `st.session_state` across page navigation |
| Trend Signal | Live prediction page outputs a colour-coded Bullish / Neutral / Bearish signal |
| Backtest Panel | Model is evaluated on the historical test set immediately after any live prediction |
| `@st.cache_data` | Dataset loading cached — eliminates redundant disk reads across page switches |

---

## 🚀 Running the Application

### Local Setup

```bash
# 1. Launch the app
streamlit run Streamlit_Code.py

# 2. Open in browser
http://localhost:8501
```

### Deploy on Streamlit Community Cloud (Free)

1. Push `app.py`, `TSLA.csv`, and `requirements.txt` to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Connect your GitHub repo and set **Main file path** → `Streamlit_Code.py`
4. Click **Deploy** — live in ~2 minutes

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| 🐍 Language | Python 3.10+ |
| 🔥 Deep Learning | PyTorch 2.0+, custom `nn.Module` subclasses |
| 🗃️ Data Computation | Pandas, NumPy |
| 📊 Visualisation | Matplotlib, Seaborn, SciPy |
| 📐 Preprocessing & Evaluation | Scikit-learn (MinMaxScaler, MSE, MAE, MAPE, TimeSeriesSplit) |
| 📈 Time-Series Analysis | Statsmodels (ACF, PACF, Seasonal Decomposition) |
| 🌐 Deployment | Streamlit 1.30+ |
| 💾 Model Persistence | `torch.save` / `torch.load`, Joblib |
| 💻 Environment | Jupyter Notebook, Google Colab |
| 🔀 Version Control | Git, GitHub |
| 📽️ Reporting | Word Document, Video Documentation |

---

## 📦 Key Deliverables

| Deliverable | Description |
|---|---|
| 📓 **Development_Code.ipynb** | Fully annotated 13-section Jupyter Notebook — 20 EDA charts, 2 model architectures, 3 forecast horizons, GridSearch tuning, model comparison |
| 🌐 **Streamlit_Code.py** | Production-ready 5-page interactive Streamlit web application |
| 🎥 **Explanatory Video** | Narrated walkthrough of the notebook pipeline and Streamlit app |
| 📋 **requirements.txt** | Pinned full dependency stack for training and deployment |

---

## 👨‍💻 Author

**Deepanshu Gupta**  
Data Science with AI Intern @ Labmentix

---

*© 2026 Deepanshu Gupta · Labmentix Internship Portfolio · All Rights Reserved*
