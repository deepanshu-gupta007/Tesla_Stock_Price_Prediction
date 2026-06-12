"""
Tesla Stock Price Prediction — Streamlit App
SimpleRNN & LSTM | PyTorch | Multi-Horizon Forecasting
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import scipy.stats as stats
import warnings
import copy
import time
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tesla Stock Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Global style
# ──────────────────────────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-darkgrid")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/e/e8/Tesla_logo.png", width=140
)
st.sidebar.title("⚙️ Configuration")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Home",
        "📊 EDA",
        "🤖 Train Models",
        "📈 Compare Models",
        "🔮 Live Prediction",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Hyperparameters**")
look_back   = st.sidebar.slider("Look-Back Window (days)", 10, 120, 60)
units       = st.sidebar.selectbox("RNN / LSTM Units", [32, 64, 128], index=1)
dropout     = st.sidebar.slider("Dropout Rate", 0.0, 0.5, 0.2, 0.05)
lr          = st.sidebar.select_slider("Learning Rate", [1e-4, 5e-4, 1e-3, 2e-3], value=1e-3)
epochs      = st.sidebar.slider("Max Epochs", 20, 200, 80, 10)
patience    = st.sidebar.slider("Early-Stop Patience", 5, 30, 10)
train_split = st.sidebar.slider("Train Split %", 60, 90, 80)
batch_size  = st.sidebar.selectbox("Batch Size", [16, 32, 64], index=1)

st.sidebar.markdown("---")
uploaded = st.sidebar.file_uploader("📂 Upload TSLA CSV", type="csv")
st.sidebar.caption("Default: built-in TSLA.csv (2010-2020)")

# ──────────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file=None):
    if file is not None:
        df = pd.read_csv(file)
    else:
        df = pd.read_csv("TSLA.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)
    df.sort_index(inplace=True)
    return df

df = load_data(uploaded)

# ──────────────────────────────────────────────────────────────────────────────
# PyTorch helpers
# ──────────────────────────────────────────────────────────────────────────────
class StockDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):  return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

class SimpleRNNModel(nn.Module):
    def __init__(self, units=64, dropout=0.2):
        super().__init__()
        self.rnn = nn.RNN(input_size=1, hidden_size=units, num_layers=2,
                          batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(units, 1)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)

class LSTMModel(nn.Module):
    def __init__(self, units=64, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=units, num_layers=2,
                            batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(units, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)

def create_sequences(data, look_back, horizon):
    X, y = [], []
    for i in range(len(data) - look_back - horizon + 1):
        X.append(data[i : i + look_back])
        y.append(data[i + look_back + horizon - 1])
    return np.array(X), np.array(y)

def train_model(model, loader, epochs, lr, patience, label="", progress_bar=None, status_text=None):
    model = model.to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    best_loss    = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    no_improve   = 0
    history      = {"train_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(X_batch)
        epoch_loss /= len(loader.dataset)
        history["train_loss"].append(epoch_loss)
        scheduler.step(epoch_loss)

        if progress_bar:
            progress_bar.progress(int(epoch / epochs * 100))
        if status_text:
            status_text.text(f"{label} | Epoch {epoch}/{epochs} | Loss: {epoch_loss:.6f}")

        if epoch_loss < best_loss - 1e-6:
            best_loss    = epoch_loss
            best_weights = copy.deepcopy(model.state_dict())
            no_improve   = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    model.load_state_dict(best_weights)
    return model, history, best_loss

def predict_model(model, X_tensor):
    model.eval()
    with torch.no_grad():
        return model(X_tensor.to(DEVICE)).cpu().numpy()

def evaluate_results(y_true_s, y_pred_s, scaler, label=""):
    y_true = scaler.inverse_transform(y_true_s.reshape(-1, 1)).flatten()
    y_pred = scaler.inverse_transform(y_pred_s.reshape(-1, 1)).flatten()
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    return {"label": label, "MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape,
            "y_true": y_true, "y_pred": y_pred}

# ──────────────────────────────────────────────────────────────────────────────
# HOME
# ──────────────────────────────────────────────────────────────────────────────
if page == "🏠 Home":
    st.title("🚗 Tesla Stock Price Prediction")
    st.subheader("SimpleRNN & LSTM  |  PyTorch  |  Multi-Horizon Forecasting")

    st.markdown("""
    This app implements the complete deep learning pipeline for **Tesla (TSLA) stock price prediction**,
    including data analysis, model training, hyperparameter comparison, and live inference.

    ---
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📅 Trading Days", f"{len(df):,}")
    col2.metric("📆 Date Range",
                f"{df.index.min().strftime('%Y-%m-%d')} → {df.index.max().strftime('%Y-%m-%d')}")
    col3.metric("💰 Price Range",
                f"${df['Adj Close'].min():.2f} – ${df['Adj Close'].max():.2f}")
    col4.metric("📊 Device", str(DEVICE).upper())

    st.markdown("---")
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(df.index, df["Adj Close"], color="royalblue", linewidth=1.2)
    ax.fill_between(df.index, df["Adj Close"], alpha=0.15, color="royalblue")
    ax.set_title("Tesla (TSLA) — Adjusted Closing Price History", fontweight="bold")
    ax.set_ylabel("Price (USD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("### 🗺️ Navigation Guide")
    st.markdown("""
    | Page | What you'll find |
    |------|-----------------|
    | **📊 EDA** | 15+ exploratory visualisations following the UBM rule |
    | **🤖 Train Models** | Train SimpleRNN & LSTM across 1-day, 5-day, 10-day horizons |
    | **📈 Compare Models** | Side-by-side metrics table and bar charts |
    | **🔮 Live Prediction** | Forecast future prices using the best trained model |
    """)

# ──────────────────────────────────────────────────────────────────────────────
# EDA
# ──────────────────────────────────────────────────────────────────────────────
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("Following the **UBM Rule**: Univariate → Bivariate → Multivariate")

    # ── Raw data preview ──────────────────────────────────────────────────────
    with st.expander("📋 Raw Dataset Preview", expanded=False):
        st.dataframe(df.head(20), use_container_width=True)
        st.write(f"Shape: {df.shape} | Missing values: {df.isnull().sum().sum()}")

    # ── Univariate ────────────────────────────────────────────────────────────
    st.subheader("1️⃣ Univariate Analysis")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df["Adj Close"], bins=60, color="steelblue", edgecolor="white", alpha=0.85)
        ax.set_title("Distribution of Adj Close Price", fontweight="bold")
        ax.set_xlabel("Price (USD)")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        stats.probplot(df["Adj Close"], dist="norm", plot=ax)
        ax.set_title("Q-Q Plot — Adj Close", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(df.index, df["Volume"] / 1e6, color="coral", alpha=0.7, width=2)
        ax.set_title("Daily Trading Volume (M)", fontweight="bold")
        ax.set_ylabel("Volume (M shares)")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        df_tmp = df.copy(); df_tmp["Year"] = df_tmp.index.year
        fig, ax = plt.subplots(figsize=(7, 4))
        df_tmp.boxplot(column="Adj Close", by="Year", ax=ax, patch_artist=True,
                       boxprops=dict(facecolor="steelblue", alpha=0.6))
        ax.set_title("Adj Close by Year", fontweight="bold")
        ax.set_xlabel("Year"); ax.set_ylabel("Price (USD)")
        plt.suptitle(""); plt.tight_layout(); st.pyplot(fig); plt.close()

    # Stats
    c1, c2, c3 = st.columns(3)
    c1.metric("Skewness", f"{df['Adj Close'].skew():.3f}")
    c2.metric("Kurtosis", f"{df['Adj Close'].kurt():.3f}")
    c3.metric("Std Dev",  f"${df['Adj Close'].std():.2f}")

    st.divider()

    # ── Bivariate ─────────────────────────────────────────────────────────────
    st.subheader("2️⃣ Bivariate Analysis")

    # Daily range vs Close
    df["Daily_Range"] = df["High"] - df["Low"]
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(df.index, df["Adj Close"], color="royalblue", linewidth=1)
    axes[0].set_title("Adj Close Price"); axes[0].set_ylabel("Price (USD)")
    axes[1].fill_between(df.index, df["Daily_Range"], color="tomato", alpha=0.6)
    axes[1].set_title("Daily High-Low Range (Intra-day Volatility)")
    axes[1].set_ylabel("Range (USD)")
    plt.suptitle("Price vs Intra-day Volatility", fontweight="bold")
    plt.tight_layout(); st.pyplot(fig); plt.close()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 5))
        sc = ax.scatter(df["Volume"] / 1e6, df["Adj Close"],
                        c=df.index.year, cmap="viridis", alpha=0.5, s=8)
        plt.colorbar(sc, ax=ax, label="Year")
        ax.set_xlabel("Volume (M)"); ax.set_ylabel("Price (USD)")
        ax.set_title(f"Price vs Volume (corr={df['Adj Close'].corr(df['Volume']):.3f})", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(df["Open"], df["Adj Close"], alpha=0.3, s=8, color="slateblue")
        lims = [df[["Open","Adj Close"]].min().min(), df[["Open","Adj Close"]].max().max()]
        ax.plot(lims, lims, "r--", linewidth=1.5, label="Open = Close")
        ax.set_xlabel("Open Price"); ax.set_ylabel("Adj Close")
        ax.set_title(f"Open vs Adj Close (corr={df['Open'].corr(df['Adj Close']):.3f})", fontweight="bold")
        ax.legend(); plt.tight_layout(); st.pyplot(fig); plt.close()

    # Moving averages
    df["MA30"]  = df["Adj Close"].rolling(30).mean()
    df["MA90"]  = df["Adj Close"].rolling(90).mean()
    df["MA200"] = df["Adj Close"].rolling(200).mean()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df.index, df["Adj Close"], color="lightsteelblue", linewidth=1,   label="Adj Close")
    ax.plot(df.index, df["MA30"],  color="orange",  linewidth=1.5, label="MA-30")
    ax.plot(df.index, df["MA90"],  color="crimson", linewidth=1.5, label="MA-90")
    ax.plot(df.index, df["MA200"], color="green",   linewidth=1.5, label="MA-200")
    ax.set_title("Adj Close with Moving Averages", fontweight="bold")
    ax.set_ylabel("Price (USD)"); ax.legend()
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # Daily returns
    df["Daily_Return"] = df["Adj Close"].pct_change() * 100
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df["Daily_Return"].dropna(), bins=80, color="steelblue", edgecolor="white", alpha=0.85)
        ax.axvline(0, color="red", linestyle="--")
        ax.set_title("Daily Return Distribution", fontweight="bold")
        ax.set_xlabel("Return (%)")
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(df.index, df["Daily_Return"], color="steelblue", linewidth=0.5, alpha=0.7)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_title("Daily Return Over Time", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    c1, c2 = st.columns(2)
    c1.metric("Mean Daily Return", f"{df['Daily_Return'].mean():.4f}%")
    c2.metric("Std Dev (Volatility)", f"{df['Daily_Return'].std():.4f}%")

    st.divider()

    # ── Multivariate ──────────────────────────────────────────────────────────
    st.subheader("3️⃣ Multivariate Analysis")

    col1, col2 = st.columns(2)
    with col1:
        numeric_df = df[["Open","High","Low","Close","Adj Close","Volume"]].dropna()
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(numeric_df.corr(), annot=True, fmt=".3f", cmap="coolwarm",
                    square=True, ax=ax, linewidths=0.5)
        ax.set_title("Feature Correlation Heatmap", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        # Rolling volatility
        df["Volatility_30"] = df["Daily_Return"].rolling(30).std()
        fig, ax = plt.subplots(figsize=(7, 6))
        ax2 = ax.twinx()
        ax.plot(df.index, df["Adj Close"], color="royalblue", linewidth=1, alpha=0.7, label="Price")
        ax2.plot(df.index, df["Volatility_30"], color="red", linewidth=1, alpha=0.8, label="30d Volatility")
        ax.set_ylabel("Price (USD)", color="royalblue")
        ax2.set_ylabel("Volatility (%)", color="red")
        ax.set_title("Price vs 30-day Rolling Volatility", fontweight="bold")
        fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # Pair plot summary table
    st.markdown("#### 📋 Descriptive Statistics")
    st.dataframe(df[["Open","High","Low","Close","Adj Close","Volume"]].describe().round(2),
                 use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# TRAIN MODELS
# ──────────────────────────────────────────────────────────────────────────────
elif page == "🤖 Train Models":
    st.title("🤖 Train SimpleRNN & LSTM Models")

    st.markdown(f"""
    **Settings** — Look-back: `{look_back}` days | Units: `{units}` | Dropout: `{dropout}` |
    LR: `{lr}` | Epochs: `{epochs}` | Patience: `{patience}` | Train split: `{train_split}%`
    """)

    horizons_map = {"1-Day": 1, "5-Day": 5, "10-Day": 10}
    selected_horizons = st.multiselect(
        "Forecast Horizons", list(horizons_map.keys()),
        default=["1-Day", "5-Day", "10-Day"]
    )
    model_types = st.multiselect("Model Types", ["SimpleRNN", "LSTM"], default=["SimpleRNN", "LSTM"])

    if st.button("🚀 Start Training", type="primary"):
        if not selected_horizons or not model_types:
            st.warning("Please select at least one horizon and one model type.")
            st.stop()

        # Prepare data
        close_data = df["Adj Close"].values.reshape(-1, 1)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(close_data).flatten()

        split_idx = int(len(scaled) * train_split / 100)
        train_scaled = scaled[:split_idx]
        test_scaled  = scaled[split_idx:]

        all_results = {}
        all_histories = {}

        for horizon_name in selected_horizons:
            horizon = horizons_map[horizon_name]
            X_train, y_train = create_sequences(train_scaled, look_back, horizon)
            X_test,  y_test  = create_sequences(
                np.concatenate([train_scaled[-look_back:], test_scaled]), look_back, horizon)

            dataset    = StockDataset(X_train, y_train)
            loader     = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            X_test_t   = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)

            for mtype in model_types:
                label = f"{mtype} — {horizon_name}"
                st.markdown(f"#### Training `{label}`")

                pb  = st.progress(0)
                stx = st.empty()

                if mtype == "SimpleRNN":
                    model = SimpleRNNModel(units=units, dropout=dropout)
                else:
                    model = LSTMModel(units=units, dropout=dropout)

                model, history, best_loss = train_model(
                    model, loader, epochs=epochs, lr=lr, patience=patience,
                    label=label, progress_bar=pb, status_text=stx
                )
                pb.empty(); stx.empty()
                st.success(f"✅ {label} done — Best loss: {best_loss:.6f}")

                preds  = predict_model(model, X_test_t)
                result = evaluate_results(y_test, preds, scaler, label=label)
                all_results[label]   = result
                all_histories[label] = history

                # Plot
                col1, col2 = st.columns(2)
                with col1:
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.plot(history["train_loss"], color="steelblue", linewidth=1.5)
                    ax.set_title(f"Training Loss — {label}", fontweight="bold")
                    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
                    plt.tight_layout(); st.pyplot(fig); plt.close()

                with col2:
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.plot(result["y_true"], label="Actual",    color="royalblue", linewidth=1.5)
                    ax.plot(result["y_pred"], label="Predicted", color="crimson",   linewidth=1.5, linestyle="--")
                    ax.set_title(f"Actual vs Predicted — {label}", fontweight="bold")
                    ax.set_xlabel("Time Steps"); ax.set_ylabel("Price (USD)")
                    ax.legend(); plt.tight_layout(); st.pyplot(fig); plt.close()

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("MSE",  f"{result['MSE']:.4f}")
                m2.metric("RMSE", f"${result['RMSE']:.2f}")
                m3.metric("MAE",  f"${result['MAE']:.2f}")
                m4.metric("MAPE", f"{result['MAPE']:.2f}%")

                st.divider()

        # Store in session state for comparison page
        st.session_state["results"]   = all_results
        st.session_state["histories"] = all_histories
        st.session_state["scaler"]    = scaler
        st.session_state["scaled"]    = scaled
        st.session_state["split_idx"] = split_idx
        st.session_state["df_index"]  = df.index

        st.success("🎉 All models trained! Go to **📈 Compare Models** to see the full comparison.")

# ──────────────────────────────────────────────────────────────────────────────
# COMPARE MODELS
# ──────────────────────────────────────────────────────────────────────────────
elif page == "📈 Compare Models":
    st.title("📈 Model Comparison")

    if "results" not in st.session_state:
        st.warning("⚠️ No trained models found. Please go to **🤖 Train Models** first.")
        st.stop()

    results = st.session_state["results"]

    # Metrics table
    rows = []
    for label, r in results.items():
        rows.append({"Model": label, "MSE": r["MSE"], "RMSE": r["RMSE"],
                     "MAE": r["MAE"], "MAPE (%)": r["MAPE"]})
    df_res = pd.DataFrame(rows).set_index("Model").round(4)

    st.subheader("📋 Performance Table")
    st.dataframe(df_res.style.highlight_min(color="#c6efce", axis=0), use_container_width=True)

    st.subheader("📊 RMSE & MAPE Comparison")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 5))
        colors = ["#4878D0" if "RNN" in l else "#EE854A" for l in df_res.index]
        df_res["RMSE"].plot(kind="bar", ax=ax, color=colors, edgecolor="white", rot=40)
        ax.set_title("RMSE by Model & Horizon", fontweight="bold")
        ax.set_ylabel("RMSE (USD)")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7, 5))
        df_res["MAPE (%)"].plot(kind="bar", ax=ax, color=colors, edgecolor="white", rot=40)
        ax.set_title("MAPE (%) by Model & Horizon", fontweight="bold")
        ax.set_ylabel("MAPE (%)")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # Overlay predictions
    st.subheader("🔀 Prediction Overlays")
    all_labels = list(results.keys())
    chosen = st.multiselect("Select models to overlay", all_labels, default=all_labels[:min(4, len(all_labels))])
    if chosen:
        fig, ax = plt.subplots(figsize=(14, 5))
        colors_overlay = ["royalblue", "crimson", "green", "orange", "purple", "brown"]
        base_true = results[chosen[0]]["y_true"]
        ax.plot(base_true, label="Actual", color="black", linewidth=2)
        for i, lbl in enumerate(chosen):
            ax.plot(results[lbl]["y_pred"], label=lbl,
                    color=colors_overlay[i % len(colors_overlay)], linewidth=1.5, linestyle="--", alpha=0.85)
        ax.set_title("Actual vs Predicted — All Selected Models", fontweight="bold")
        ax.set_xlabel("Time Steps (Test Set)"); ax.set_ylabel("Price (USD)")
        ax.legend(fontsize=9); plt.tight_layout(); st.pyplot(fig); plt.close()

    # Training loss comparison
    if "histories" in st.session_state:
        st.subheader("📉 Training Loss Curves")
        histories = st.session_state["histories"]
        fig, ax = plt.subplots(figsize=(14, 5))
        for i, (lbl, hist) in enumerate(histories.items()):
            ax.plot(hist["train_loss"], label=lbl, linewidth=1.5,
                    color=colors_overlay[i % len(colors_overlay)])
        ax.set_title("Training Loss — All Models", fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
        ax.legend(fontsize=9); plt.tight_layout(); st.pyplot(fig); plt.close()

    # Best model highlight
    best_label = df_res["RMSE"].idxmin()
    st.success(f"🏆 **Best Model by RMSE:** `{best_label}` — RMSE: **${df_res.loc[best_label, 'RMSE']:.4f}**")

    st.subheader("💡 Key Insights")
    st.markdown("""
    | Insight | Explanation |
    |---------|-------------|
    | **LSTM vs SimpleRNN** | LSTM captures long-range dependencies via gated cell state; SimpleRNN suffers from vanishing gradients on longer sequences |
    | **Horizon Effect** | Prediction error grows with forecast horizon — uncertainty accumulates |
    | **Gradient Clipping** | Essential for SimpleRNN stability (max_norm=1.0 applied during training) |
    | **Early Stopping** | Prevents overfitting; best weights restored automatically |
    | **MinMax Scaling** | Normalising prices [0,1] ensures faster, stable convergence |
    """)

# ──────────────────────────────────────────────────────────────────────────────
# LIVE PREDICTION
# ──────────────────────────────────────────────────────────────────────────────
elif page == "🔮 Live Prediction":
    st.title("🔮 Live Stock Price Prediction")

    st.markdown("""
    Enter recent closing prices (or use the auto-filled values from the dataset tail)
    to forecast future Tesla stock prices using the trained LSTM model.
    """)

    # ── Prep data using sidebar settings ────────────────────────────────────
    close_data   = df["Adj Close"].values.reshape(-1, 1)
    scaler_live  = MinMaxScaler()
    scaled_live  = scaler_live.fit_transform(close_data).flatten()
    split_idx    = int(len(scaled_live) * train_split / 100)
    train_scaled = scaled_live[:split_idx]
    test_scaled  = scaled_live[split_idx:]

    st.subheader("📥 Input Recent Prices")
    use_real = st.checkbox("Auto-fill with last N days from dataset", value=True)

    if use_real:
        recent_prices = df["Adj Close"].values[-look_back:].tolist()
        st.info(f"Using last {look_back} actual closing prices from the dataset ({df.index[-look_back].date()} → {df.index[-1].date()})")
    else:
        default_val = df["Adj Close"].values[-1]
        price_input = st.text_area(
            f"Enter {look_back} comma-separated closing prices (most recent last):",
            value=", ".join([f"{v:.2f}" for v in df["Adj Close"].values[-look_back:]])
        )
        try:
            recent_prices = [float(x.strip()) for x in price_input.split(",")]
        except:
            st.error("Invalid input. Please enter comma-separated numbers.")
            st.stop()

    if len(recent_prices) < look_back:
        st.error(f"Please provide at least {look_back} prices.")
        st.stop()

    recent_prices = np.array(recent_prices[-look_back:]).reshape(-1, 1)

    forecast_horizon = st.radio("Forecast Horizon", [1, 5, 10], horizontal=True,
                                 format_func=lambda x: f"{x} Day{'s' if x > 1 else ''}")
    model_choice = st.radio("Model Type", ["LSTM", "SimpleRNN"], horizontal=True)

    if st.button("🔮 Predict", type="primary"):
        with st.spinner("Training model on full data..."):
            # Train on full data
            full_dataset = StockDataset(
                *create_sequences(scaled_live, look_back, forecast_horizon)
            )
            full_loader  = DataLoader(full_dataset, batch_size=batch_size, shuffle=True)

            if model_choice == "LSTM":
                live_model = LSTMModel(units=units, dropout=dropout)
            else:
                live_model = SimpleRNNModel(units=units, dropout=dropout)

            live_model, _, _ = train_model(
                live_model, full_loader, epochs=min(epochs, 60), lr=lr, patience=patience,
                label="Live Model"
            )

        # Scale input
        inp_scaled = scaler_live.transform(recent_prices).flatten()
        X_inp = torch.tensor(inp_scaled, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)

        # Predict
        live_model.eval()
        with torch.no_grad():
            pred_scaled = live_model(X_inp.to(DEVICE)).cpu().numpy()

        pred_price = scaler_live.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[0]
        last_price = float(recent_prices[-1][0])
        change     = pred_price - last_price
        pct_change = change / last_price * 100

        st.markdown("---")
        st.subheader("📊 Prediction Results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Last Known Price", f"${last_price:.2f}")
        c2.metric(f"Predicted (t+{forecast_horizon}d)", f"${pred_price:.2f}",
                  delta=f"{change:+.2f} ({pct_change:+.2f}%)")
        c3.metric("Model", model_choice)
        c4.metric("Horizon", f"{forecast_horizon} Day(s)")

        # Trend signal
        if pct_change > 1:
            st.success(f"📈 **Bullish Signal** — Model predicts a {pct_change:.2f}% gain over {forecast_horizon} day(s).")
        elif pct_change < -1:
            st.error(f"📉 **Bearish Signal** — Model predicts a {abs(pct_change):.2f}% drop over {forecast_horizon} day(s).")
        else:
            st.info(f"➡️ **Neutral Signal** — Model predicts relatively stable prices ({pct_change:+.2f}%).")

        # Visualisation
        fig, ax = plt.subplots(figsize=(12, 5))
        recent_vals = recent_prices.flatten()
        x_hist = list(range(len(recent_vals)))
        x_pred = [len(recent_vals) - 1 + forecast_horizon]

        ax.plot(x_hist, recent_vals, color="royalblue", linewidth=2, label="Input Prices")
        ax.scatter([len(recent_vals) - 1], [last_price], color="royalblue", s=80, zorder=5)
        ax.scatter(x_pred, [pred_price], color="crimson", s=120, zorder=5,
                   label=f"Predicted (t+{forecast_horizon}d)", marker="*")
        ax.plot([len(recent_vals) - 1, x_pred[0]], [last_price, pred_price],
                color="crimson", linewidth=1.5, linestyle="--", alpha=0.7)

        ax.axvline(len(recent_vals) - 1, color="gray", linestyle=":", alpha=0.6, label="Today")
        ax.set_title(f"Tesla Stock Price — {model_choice} Prediction ({forecast_horizon}d horizon)",
                     fontweight="bold")
        ax.set_xlabel("Days"); ax.set_ylabel("Price (USD)")
        ax.legend(); plt.tight_layout(); st.pyplot(fig); plt.close()

        st.caption("⚠️ **Disclaimer:** This prediction is for educational/research purposes only and should not be used for actual trading decisions.")

        # Backtesting on test set
        st.subheader("🔍 Model Backtesting (Test Set)")
        X_test, y_test = create_sequences(
            np.concatenate([train_scaled[-look_back:], test_scaled]), look_back, forecast_horizon
        )
        X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)
        bt_preds = predict_model(live_model, X_test_t)
        bt_res   = evaluate_results(y_test, bt_preds, scaler_live, label=f"{model_choice} — {forecast_horizon}d Backtest")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Backtest MSE",  f"{bt_res['MSE']:.4f}")
        c2.metric("Backtest RMSE", f"${bt_res['RMSE']:.2f}")
        c3.metric("Backtest MAE",  f"${bt_res['MAE']:.2f}")
        c4.metric("Backtest MAPE", f"{bt_res['MAPE']:.2f}%")

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(bt_res["y_true"], label="Actual",    color="royalblue", linewidth=1.5)
        ax.plot(bt_res["y_pred"], label="Predicted", color="crimson",   linewidth=1.5, linestyle="--")
        ax.set_title(f"Backtest: Actual vs Predicted — {model_choice} ({forecast_horizon}d)", fontweight="bold")
        ax.set_xlabel("Test Set Time Steps"); ax.set_ylabel("Price (USD)")
        ax.legend(); plt.tight_layout(); st.pyplot(fig); plt.close()

# ──────────────────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption("Tesla Stock Price Prediction\nSimpleRNN & LSTM | PyTorch\nDomain: Financial Services")
