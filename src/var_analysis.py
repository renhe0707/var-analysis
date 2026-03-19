"""
投资组合风险管理与VaR分析
Portfolio Risk Management & Value-at-Risk Analysis

Implements:
1. Historical Simulation VaR/CVaR
2. Monte Carlo Simulation VaR/CVaR
3. Stress Testing (COVID-2020, Fed Hike 2022)
4. Professional visualizations
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import os
import json
import time

# ── Font Setup ──
_cjk = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(_cjk):
    fm.fontManager.addfont(_cjk)
    fm._load_fontmanager(try_read_cache=False)
    _font = "Noto Sans CJK JP"
else:
    _font = "DejaVu Sans"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#FAFAFA",
    "axes.grid": True, "grid.alpha": 0.25, "grid.color": "#E0E0E0",
    "font.size": 11, "axes.titlesize": 15, "figure.dpi": 150, "savefig.dpi": 150,
    "font.family": [_font, "DejaVu Sans", "sans-serif"],
    "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
})

# Colors
C = {
    "CSI300": "#1565C0", "CSI500": "#E53935", "Gold": "#F9A825",
    "ChinaBond": "#2E7D32", "SP500": "#7B1FA2",
    "port": "#1565C0", "neg": "#C62828", "pos": "#2E7D32", "mc": "#EF6C00",
}

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "output", "figures")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

def _save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name), bbox_inches="tight", dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  Saved: {name}")


# ══════════════════════════════════════════
# 1. DATA FETCHING
# ══════════════════════════════════════════

ASSETS = ["CSI300", "CSI500", "Gold", "ChinaBond", "SP500"]
ASSET_NAMES = {
    "CSI300": "CSI 300 沪深300",
    "CSI500": "CSI 500 中证500",
    "Gold": "Gold Au99.99 黄金",
    "ChinaBond": "Gov Bond Index 国债指数",
    "SP500": "S&P 500 ETF (513500)",
}
WEIGHTS = {"CSI300": 0.30, "CSI500": 0.20, "Gold": 0.15, "ChinaBond": 0.25, "SP500": 0.10}


def fetch_data():
    """Fetch daily price data for all 5 assets via AKShare"""
    import akshare as ak

    fetchers = {
        "CSI300": lambda: ak.stock_zh_index_hist_csindex(symbol="000300", start_date="20200101", end_date="20260318"),
        "CSI500": lambda: ak.stock_zh_index_hist_csindex(symbol="000905", start_date="20200101", end_date="20260318"),
        "Gold": lambda: ak.spot_hist_sge(symbol="Au99.99"),
        "ChinaBond": lambda: ak.stock_zh_index_hist_csindex(symbol="000012", start_date="20200101", end_date="20260318"),
        "SP500": lambda: ak.fund_etf_hist_em(symbol="513500", period="daily", start_date="20200101", end_date="20260318", adjust="qfq"),
    }
    col_map = {
        "CSI300": ("日期", "收盘"), "CSI500": ("日期", "收盘"),
        "Gold": ("日期", "收盘价"), "ChinaBond": ("日期", "收盘"),
        "SP500": ("日期", "收盘"),
    }

    all_prices = {}
    for name in ASSETS:
        print(f"  Fetching {name}...")
        df = fetchers[name]()
        date_col, close_col = col_map[name]
        df = df.rename(columns={date_col: "date", close_col: "close"})
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= "2020-01-01"][["date", "close"]].sort_values("date").reset_index(drop=True)
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        all_prices[name] = df
        print(f"    {len(df)} rows: {df['date'].min().date()} → {df['date'].max().date()}")
        time.sleep(0.3)

    # Merge on common dates
    merged = all_prices["CSI300"][["date"]].copy()
    for name in ASSETS:
        merged = merged.merge(all_prices[name].rename(columns={"close": name}), on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(os.path.join(DATA_DIR, "prices.csv"), index=False)
    print(f"\n  Merged: {len(merged)} trading days, {merged['date'].min().date()} → {merged['date'].max().date()}")
    return merged


def load_data():
    return pd.read_csv(os.path.join(DATA_DIR, "prices.csv"), parse_dates=["date"])


# ══════════════════════════════════════════
# 2. RETURNS & PORTFOLIO CONSTRUCTION
# ══════════════════════════════════════════

def compute_returns(prices):
    """Compute daily log returns and portfolio return"""
    returns = pd.DataFrame({"date": prices["date"].iloc[1:].values})
    for a in ASSETS:
        returns[a] = np.log(prices[a].values[1:] / prices[a].values[:-1])

    # Portfolio return = weighted sum
    returns["portfolio"] = sum(WEIGHTS[a] * returns[a] for a in ASSETS)
    return returns


# ══════════════════════════════════════════
# 3. HISTORICAL SIMULATION VaR
# ══════════════════════════════════════════

def historical_var(returns, confidence=0.95):
    """
    Historical Simulation VaR & CVaR

    VaR = negative of the (1-confidence) percentile of portfolio returns
    CVaR = mean of returns below VaR threshold
    """
    port_ret = returns["portfolio"].values
    alpha = 1 - confidence
    var_threshold = np.percentile(port_ret, alpha * 100)
    var = -var_threshold  # VaR is reported as positive number
    cvar = -port_ret[port_ret <= var_threshold].mean()

    return {
        "method": "Historical Simulation",
        "confidence": confidence,
        "var_daily": var,
        "cvar_daily": cvar,
        "var_10day": var * np.sqrt(10),
        "cvar_10day": cvar * np.sqrt(10),
        "var_threshold": var_threshold,
        "n_observations": len(port_ret),
        "n_exceedances": int(np.sum(port_ret <= var_threshold)),
    }


# ══════════════════════════════════════════
# 4. MONTE CARLO SIMULATION VaR
# ══════════════════════════════════════════

def monte_carlo_var(returns, confidence=0.95, n_sims=50000, horizon=1, seed=42):
    """
    Parametric Monte Carlo VaR using multivariate normal distribution.

    1. Estimate mean vector & covariance matrix from historical returns
    2. Simulate n_sims portfolio returns
    3. Compute VaR/CVaR from simulated distribution
    """
    np.random.seed(seed)
    asset_returns = returns[ASSETS].values
    weights = np.array([WEIGHTS[a] for a in ASSETS])

    mu = asset_returns.mean(axis=0)
    cov = np.cov(asset_returns, rowvar=False)

    # Simulate
    simulated = np.random.multivariate_normal(mu * horizon, cov * horizon, size=n_sims)
    port_sims = simulated @ weights

    alpha = 1 - confidence
    var_threshold = np.percentile(port_sims, alpha * 100)
    var = -var_threshold
    cvar = -port_sims[port_sims <= var_threshold].mean()

    return {
        "method": "Monte Carlo Simulation",
        "confidence": confidence,
        "var_daily": var,
        "cvar_daily": cvar,
        "var_10day": var * np.sqrt(10),
        "cvar_10day": cvar * np.sqrt(10),
        "n_simulations": n_sims,
        "horizon_days": horizon,
        "portfolio_sims": port_sims,  # for plotting
        "mu": mu.tolist(),
        "cov_diag": np.diag(cov).tolist(),
    }


# ══════════════════════════════════════════
# 5. STRESS TESTING
# ══════════════════════════════════════════

STRESS_SCENARIOS = {
    "COVID Crash 新冠暴跌\n(2020-01 to 2020-03)": ("2020-01-02", "2020-03-31"),
    "Fed Hike Cycle 加息周期\n(2022-01 to 2022-10)": ("2022-01-04", "2022-10-31"),
    "China Bear 中国熊市\n(2023-01 to 2024-01)": ("2023-01-03", "2024-01-31"),
}


def run_stress_tests(prices, returns):
    """Compute portfolio loss under historical stress scenarios"""
    results = {}
    for scenario, (start, end) in STRESS_SCENARIOS.items():
        mask = (returns["date"] >= start) & (returns["date"] <= end)
        scenario_returns = returns[mask]

        if len(scenario_returns) == 0:
            continue

        # Cumulative return per asset
        asset_cum = {}
        for a in ASSETS:
            cum_ret = np.exp(scenario_returns[a].sum()) - 1
            asset_cum[a] = cum_ret

        port_cum = np.exp(scenario_returns["portfolio"].sum()) - 1

        # Max drawdown during scenario
        cum_nav = np.exp(scenario_returns["portfolio"].cumsum())
        running_max = np.maximum.accumulate(cum_nav)
        max_dd = (cum_nav / running_max - 1).min()

        # Daily VaR during scenario
        worst_day = scenario_returns["portfolio"].min()

        results[scenario] = {
            "period": f"{start} → {end}",
            "trading_days": len(scenario_returns),
            "portfolio_return": port_cum,
            "max_drawdown": max_dd,
            "worst_daily_loss": worst_day,
            "asset_returns": asset_cum,
        }

    return results


# ══════════════════════════════════════════
# 6. HYPOTHETICAL STRESS SCENARIOS
# ══════════════════════════════════════════

def run_hypothetical_stress(returns):
    """User-defined hypothetical shocks"""
    scenarios = {
        "Equities -30%,\nBonds +5%": {"CSI300": -0.30, "CSI500": -0.30, "Gold": 0.10, "ChinaBond": 0.05, "SP500": -0.30},
        "Rate Shock:\nBonds -10%": {"CSI300": -0.05, "CSI500": -0.05, "Gold": 0.05, "ChinaBond": -0.10, "SP500": -0.05},
        "USD Crash:\nGold +20%": {"CSI300": 0.05, "CSI500": 0.05, "Gold": 0.20, "ChinaBond": 0.02, "SP500": -0.15},
        "Black Swan:\nAll -20%": {"CSI300": -0.20, "CSI500": -0.25, "Gold": -0.10, "ChinaBond": -0.05, "SP500": -0.20},
    }
    results = {}
    for name, shocks in scenarios.items():
        port_return = sum(WEIGHTS[a] * shocks[a] for a in ASSETS)
        results[name] = {"shocks": shocks, "portfolio_return": port_return}
    return results


# ══════════════════════════════════════════
# 7. VISUALIZATIONS
# ══════════════════════════════════════════

def plot_portfolio_nav(prices):
    """Chart 1: Normalized asset prices + portfolio NAV"""
    fig, ax = plt.subplots(figsize=(14, 6))
    dates = prices["date"]

    for a in ASSETS:
        normalized = prices[a] / prices[a].iloc[0]
        ax.plot(dates, normalized, linewidth=1.5, label=ASSET_NAMES[a], color=C[a], alpha=0.8)

    # Portfolio NAV
    port_nav = sum(WEIGHTS[a] * prices[a] / prices[a].iloc[0] for a in ASSETS)
    ax.plot(dates, port_nav, linewidth=2.5, label="Portfolio 组合", color="black", linestyle="-")

    ax.set_ylabel("Normalized Price (Base=1.0) 归一化价格")
    ax.set_title("Multi-Asset Portfolio — Normalized Prices (2020–2026)\n多资产组合 — 归一化价格走势", fontsize=16, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=9)

    # Weight annotation
    weight_str = " | ".join(f"{a}: {WEIGHTS[a]:.0%}" for a in ASSETS)
    ax.text(0.5, -0.15, f"Weights 权重: {weight_str}", transform=ax.transAxes,
            ha="center", fontsize=9, color="#666666")

    _save(fig, "01_portfolio_nav.png")


def plot_return_distribution(returns, hist_result, mc_result):
    """Chart 2: Portfolio return distribution + VaR lines"""
    port_ret = returns["portfolio"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Historical
    ax1.hist(port_ret, bins=80, density=True, alpha=0.7, color=C["port"], edgecolor="white", linewidth=0.3)
    var_line = hist_result["var_threshold"]
    cvar_val = -hist_result["cvar_daily"]
    ax1.axvline(var_line, color=C["neg"], linewidth=2, linestyle="--", label=f"95% VaR = {-var_line:.2%}")
    ax1.axvline(cvar_val, color=C["mc"], linewidth=2, linestyle=":", label=f"95% CVaR = {-cvar_val:.2%}")
    ax1.set_xlabel("Daily Return 日收益率")
    ax1.set_ylabel("Density 密度")
    ax1.set_title("Historical Distribution\n历史模拟法", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    # Shade tail
    x_fill = np.linspace(port_ret.min(), var_line, 100)
    from scipy.stats import gaussian_kde
    try:
        kde = gaussian_kde(port_ret)
        ax1.fill_between(x_fill, kde(x_fill), alpha=0.3, color=C["neg"])
    except Exception:
        pass

    # Right: Monte Carlo
    mc_sims = mc_result["portfolio_sims"]
    mc_var = -mc_result["var_daily"]
    mc_cvar = -mc_result["cvar_daily"]
    ax2.hist(mc_sims, bins=100, density=True, alpha=0.7, color=C["mc"], edgecolor="white", linewidth=0.3)
    ax2.axvline(mc_var, color=C["neg"], linewidth=2, linestyle="--", label=f"95% VaR = {-mc_var:.2%}")
    ax2.axvline(mc_cvar, color="#7B1FA2", linewidth=2, linestyle=":", label=f"95% CVaR = {-mc_cvar:.2%}")
    ax2.set_xlabel("Simulated Daily Return 模拟日收益率")
    ax2.set_title(f"Monte Carlo ({mc_result['n_simulations']:,} sims)\n蒙特卡洛模拟", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    fig.suptitle("Portfolio Return Distribution & VaR\n组合收益分布与VaR", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "02_var_distribution.png")


def plot_var_comparison(hist_result, mc_result):
    """Chart 3: VaR/CVaR comparison table"""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.axis("off")

    rows = [
        ["Metric 指标", "Historical 历史模拟", "Monte Carlo 蒙特卡洛", "Difference 差异"],
        ["95% Daily VaR 日VaR",
         f"{hist_result['var_daily']:.3%}",
         f"{mc_result['var_daily']:.3%}",
         f"{abs(hist_result['var_daily'] - mc_result['var_daily']):.3%}"],
        ["95% Daily CVaR 日CVaR",
         f"{hist_result['cvar_daily']:.3%}",
         f"{mc_result['cvar_daily']:.3%}",
         f"{abs(hist_result['cvar_daily'] - mc_result['cvar_daily']):.3%}"],
        ["10-Day VaR 10日VaR",
         f"{hist_result['var_10day']:.3%}",
         f"{mc_result['var_10day']:.3%}",
         f"{abs(hist_result['var_10day'] - mc_result['var_10day']):.3%}"],
        ["10-Day CVaR 10日CVaR",
         f"{hist_result['cvar_10day']:.3%}",
         f"{mc_result['cvar_10day']:.3%}",
         f"{abs(hist_result['cvar_10day'] - mc_result['cvar_10day']):.3%}"],
        ["Sample Size 样本量",
         f"{hist_result['n_observations']:,} days",
         f"{mc_result['n_simulations']:,} sims", "—"],
    ]

    table = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.3, 2.2)

    # Header
    for j in range(4):
        table[0, j].set_facecolor(C["port"])
        table[0, j].set_text_props(color="white", fontweight="bold", fontsize=12)
    # Rows
    for i in range(1, len(rows)):
        bg = "#EEF2F7" if i % 2 == 0 else "white"
        for j in range(4):
            table[i, j].set_facecolor(bg)
            table[i, j].set_edgecolor("#DDDDDD")
            table[i, j].set_text_props(fontsize=12)

    ax.set_title("VaR / CVaR Method Comparison\nVaR / CVaR 方法对比", fontsize=16, fontweight="bold", pad=30)
    _save(fig, "03_var_comparison.png")


def plot_stress_tests(stress_results, hypo_results):
    """Chart 4: Stress test results"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Historical stress scenarios
    scenarios = list(stress_results.keys())
    port_returns = [stress_results[s]["portfolio_return"] for s in scenarios]
    max_dds = [stress_results[s]["max_drawdown"] for s in scenarios]

    y = np.arange(len(scenarios))
    bars = ax1.barh(y, port_returns, height=0.35, color=[C["neg"] if r < 0 else C["pos"] for r in port_returns],
                    alpha=0.85, label="Cumul. Return 累计收益")
    ax1.barh(y - 0.35, max_dds, height=0.35, color="#7B1FA2", alpha=0.6, label="Max Drawdown 最大回撤")

    for i, (pr, md) in enumerate(zip(port_returns, max_dds)):
        ax1.text(pr + (0.005 if pr >= 0 else -0.005), y[i], f"{pr:.1%}",
                 va="center", ha="left" if pr >= 0 else "right", fontsize=9, fontweight="bold")
        ax1.text(md - 0.005, y[i] - 0.35, f"{md:.1%}",
                 va="center", ha="right", fontsize=9, color="#7B1FA2")

    ax1.set_yticks(y - 0.175)
    ax1.set_yticklabels(scenarios, fontsize=9)
    ax1.set_xlabel("Return 收益率")
    ax1.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax1.set_title("Historical Stress Tests\n历史压力测试", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.axvline(0, color="#333333", linewidth=0.8)

    # Right: Hypothetical scenarios
    hypo_names = list(hypo_results.keys())
    hypo_rets = [hypo_results[s]["portfolio_return"] for s in hypo_names]

    y2 = np.arange(len(hypo_names))
    colors = [C["neg"] if r < 0 else C["pos"] for r in hypo_rets]
    bars2 = ax2.barh(y2, hypo_rets, height=0.5, color=colors, alpha=0.85, edgecolor="white")

    for i, r in enumerate(hypo_rets):
        ax2.text(r + (0.003 if r >= 0 else -0.003), y2[i], f"{r:.1%}",
                 va="center", ha="left" if r >= 0 else "right", fontsize=10, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(hypo_names, fontsize=9)
    ax2.set_xlabel("Portfolio Return 组合收益")
    ax2.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax2.set_title("Hypothetical Stress Scenarios\n假设极端情景", fontsize=13, fontweight="bold")
    ax2.axvline(0, color="#333333", linewidth=0.8)

    fig.suptitle("Stress Testing Results\n压力测试结果", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "04_stress_tests.png")


def plot_correlation_matrix(returns):
    """Chart 5: Asset correlation heatmap"""
    corr = returns[ASSETS].corr()

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")

    labels = [ASSET_NAMES[a].split(" ")[0] + "\n" + ASSET_NAMES[a].split(" ")[-1] for a in ASSETS]
    ax.set_xticks(range(len(ASSETS)))
    ax.set_xticklabels(labels, fontsize=9, rotation=0, ha="center")
    ax.set_yticks(range(len(ASSETS)))
    ax.set_yticklabels(labels, fontsize=9)

    # Annotate values
    for i in range(len(ASSETS)):
        for j in range(len(ASSETS)):
            color = "white" if abs(corr.values[i, j]) > 0.5 else "black"
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=12, fontweight="bold", color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Correlation 相关系数", fontsize=10)
    ax.set_title("Asset Correlation Matrix\n资产相关性矩阵", fontsize=15, fontweight="bold", pad=15)
    fig.tight_layout()
    _save(fig, "05_correlation.png")


def plot_rolling_var(returns, window=252):
    """Chart 6: Rolling 1-year VaR"""
    port_ret = returns["portfolio"].values
    dates = returns["date"].values
    n = len(port_ret)

    rolling_var = np.full(n, np.nan)
    rolling_cvar = np.full(n, np.nan)

    for i in range(window, n):
        window_ret = port_ret[i - window:i]
        var_thresh = np.percentile(window_ret, 5)
        rolling_var[i] = -var_thresh
        rolling_cvar[i] = -window_ret[window_ret <= var_thresh].mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, rolling_var, color=C["neg"], linewidth=1.5, label="Rolling 95% VaR")
    ax.plot(dates, rolling_cvar, color=C["mc"], linewidth=1.5, linestyle="--", label="Rolling 95% CVaR")
    ax.fill_between(dates, rolling_var, rolling_cvar, alpha=0.15, color=C["mc"])

    ax.set_ylabel("Daily VaR / CVaR")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title(f"Rolling {window}-Day VaR & CVaR\n滚动{window}日 VaR 与 CVaR", fontsize=15, fontweight="bold")
    ax.legend(fontsize=10, framealpha=0.9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=9)
    _save(fig, "06_rolling_var.png")


# ══════════════════════════════════════════
# 8. MAIN PIPELINE
# ══════════════════════════════════════════

def main(no_fetch=False):
    print("=" * 60)
    print("PORTFOLIO RISK MANAGEMENT & VaR ANALYSIS")
    print("投资组合风险管理与VaR分析")
    print("=" * 60)

    # Step 1: Data
    if no_fetch:
        print("\n[1/6] Loading cached data...")
        prices = load_data()
    else:
        print("\n[1/6] Fetching market data...")
        prices = fetch_data()

    # Step 2: Returns
    print("\n[2/6] Computing returns...")
    returns = compute_returns(prices)
    returns.to_csv(os.path.join(DATA_DIR, "returns.csv"), index=False)
    print(f"  {len(returns)} daily returns computed")
    print(f"  Portfolio daily: mean={returns['portfolio'].mean():.4%}, std={returns['portfolio'].std():.4%}")

    # Step 3: Historical VaR
    print("\n[3/6] Historical Simulation VaR...")
    hist_95 = historical_var(returns, 0.95)
    hist_99 = historical_var(returns, 0.99)
    print(f"  95% VaR = {hist_95['var_daily']:.3%} (daily), CVaR = {hist_95['cvar_daily']:.3%}")
    print(f"  99% VaR = {hist_99['var_daily']:.3%} (daily), CVaR = {hist_99['cvar_daily']:.3%}")

    # Step 4: Monte Carlo VaR
    print("\n[4/6] Monte Carlo VaR (50,000 simulations)...")
    mc_95 = monte_carlo_var(returns, 0.95, n_sims=50000)
    mc_99 = monte_carlo_var(returns, 0.99, n_sims=50000)
    print(f"  95% VaR = {mc_95['var_daily']:.3%} (daily), CVaR = {mc_95['cvar_daily']:.3%}")
    print(f"  99% VaR = {mc_99['var_daily']:.3%} (daily), CVaR = {mc_99['cvar_daily']:.3%}")

    # Step 5: Stress Tests
    print("\n[5/6] Running stress tests...")
    stress_results = run_stress_tests(prices, returns)
    for name, res in stress_results.items():
        label = name.split("\n")[0]
        print(f"  {label}: Portfolio {res['portfolio_return']:.1%}, MaxDD {res['max_drawdown']:.1%}")

    hypo_results = run_hypothetical_stress(returns)
    for name, res in hypo_results.items():
        label = name.split("\n")[0]
        print(f"  {label}: Portfolio {res['portfolio_return']:.1%}")

    # Step 6: Visualizations
    print("\n[6/6] Generating charts...")
    plot_portfolio_nav(prices)
    plot_return_distribution(returns, hist_95, mc_95)
    plot_var_comparison(hist_95, mc_95)
    plot_stress_tests(stress_results, hypo_results)
    plot_correlation_matrix(returns)
    plot_rolling_var(returns)

    # Save results
    results_out = {
        "portfolio_weights": WEIGHTS,
        "historical_var_95": {k: v for k, v in hist_95.items() if k != "portfolio_sims"},
        "historical_var_99": {k: v for k, v in hist_99.items() if k != "portfolio_sims"},
        "monte_carlo_var_95": {k: v for k, v in mc_95.items() if k != "portfolio_sims"},
        "monte_carlo_var_99": {k: v for k, v in mc_99.items() if k != "portfolio_sims"},
        "stress_tests": {k: {kk: vv for kk, vv in v.items()} for k, v in stress_results.items()},
        "hypothetical_stress": hypo_results,
    }
    with open(os.path.join(OUT_DIR, "var_results.json"), "w", encoding="utf-8") as f:
        json.dump(results_out, f, ensure_ascii=False, indent=2, default=str)

    print("\n" + "=" * 60)
    print("DONE! Results saved to output/")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-fetch", action="store_true")
    args = parser.parse_args()
    main(no_fetch=args.no_fetch)
