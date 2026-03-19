# Portfolio Risk Management & VaR Analysis

# 投资组合风险管理与VaR分析

**Author 作者**: Robert Ren (任禾) | Purdue University  
**Date 日期**: March 2026

---

## Overview 概述

This project constructs a multi-asset portfolio and performs comprehensive risk analysis using **Historical Simulation** and **Monte Carlo** methods to compute Value-at-Risk (VaR) and Conditional VaR (CVaR). Stress testing evaluates portfolio resilience under historical and hypothetical extreme scenarios.

本项目构建多资产组合，使用**历史模拟法**和**蒙特卡洛方法**计算在险价值（VaR）和条件在险价值（CVaR），并通过压力测试评估组合在极端情景下的抗风险能力。

## Portfolio Construction 组合构建

| Asset 资产 | Ticker | Weight 权重 | Rationale |
|-----------|--------|------------|-----------|
| CSI 300 沪深300 | 000300 | 30% | China large-cap equity |
| CSI 500 中证500 | 000905 | 20% | China mid-cap equity |
| Gold Au99.99 黄金 | Au99.99 | 15% | Safe-haven & inflation hedge |
| Gov Bond 国债指数 | 000012 | 25% | Fixed income / risk reduction |
| S&P 500 ETF | 513500 | 10% | US equity / global diversification |

Data period: **Jan 2020 – Mar 2026** (1,498 trading days)

## Key Results 核心结果

### VaR / CVaR Comparison VaR对比

| Metric | Historical Simulation | Monte Carlo (50K sims) |
|--------|----------------------|----------------------|
| **95% Daily VaR** | **1.03%** | **1.10%** |
| **95% Daily CVaR** | **1.61%** | **1.39%** |
| **99% Daily VaR** | 1.66% | 1.57% |
| **10-Day 95% VaR** | 3.24% | 3.47% |

> Historical CVaR is higher than Monte Carlo CVaR because real returns exhibit **negative skewness (-0.68)** and **fat tails (kurtosis 7.19)**, which the normal distribution assumption in Monte Carlo underestimates.

> 历史CVaR高于蒙特卡洛CVaR，因为真实收益率呈现**负偏度(-0.68)**和**厚尾特征(峰度7.19)**，正态分布假设低估了尾部风险。

### Portfolio Statistics 组合统计

| Metric | Value |
|--------|-------|
| Annualized Return 年化收益 | 7.24% |
| Annualized Volatility 年化波动 | 10.89% |
| Daily Sharpe (approx) | ~0.66 |
| Worst Daily Loss 最大单日亏损 | -5.70% |

### Stress Test Results 压力测试结果

| Scenario 情景 | Portfolio Return | Max Drawdown |
|--------------|------------------|-------------|
| COVID Crash 新冠暴跌 (Jan–Mar 2020) | **-5.1%** | -11.2% |
| Fed Hike Cycle 加息周期 (Jan–Oct 2022) | **-13.3%** | -13.3% |
| China Bear 中国熊市 (Jan 2023–Jan 2024) | **-3.5%** | -9.3% |
| Hypothetical: Equities -30%, Bonds +5% | **-15.2%** | — |
| Hypothetical: Black Swan All -20% | **-15.8%** | — |

## Charts 图表

### Portfolio NAV 组合净值
![Portfolio NAV](output/figures/01_portfolio_nav.png)

### VaR Distribution 收益分布与VaR
![VaR Distribution](output/figures/02_var_distribution.png)

### VaR Method Comparison 方法对比
![VaR Comparison](output/figures/03_var_comparison.png)

### Stress Testing 压力测试
![Stress Tests](output/figures/04_stress_tests.png)

### Asset Correlation 资产相关性
![Correlation](output/figures/05_correlation.png)

### Rolling VaR 滚动VaR
![Rolling VaR](output/figures/06_rolling_var.png)

## Project Structure 项目结构

```
var-analysis/
├── main.py                      # Entry point
├── src/
│   └── var_analysis.py          # Data, VaR, stress test, charts (all-in-one)
├── data/
│   ├── prices.csv               # Raw daily prices (5 assets)
│   └── returns.csv              # Daily log returns
├── output/
│   ├── var_results.json         # All numerical results
│   └── figures/                 # 6 charts
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Full pipeline (fetch data + compute + charts)
python main.py

# Use cached data
python main.py --no-fetch
```

## Methodology 方法论

### Historical Simulation 历史模拟法

Uses the empirical distribution of past portfolio returns. VaR is the (1−α) percentile; CVaR is the mean of returns below the VaR threshold. No distributional assumptions — captures fat tails and skewness naturally.

使用组合历史收益率的经验分布。VaR取(1−α)分位数，CVaR取低于VaR阈值的收益均值。无需分布假设，自然捕捉厚尾和偏度。

### Monte Carlo Simulation 蒙特卡洛模拟

Assumes asset returns follow a multivariate normal distribution. Estimates mean vector and covariance matrix from historical data, then simulates 50,000 portfolio return paths. VaR/CVaR computed from the simulated distribution.

假设资产收益率服从多元正态分布。从历史数据估计均值向量和协方差矩阵，模拟50,000条组合收益路径，从模拟分布中计算VaR/CVaR。

### Key Difference 关键差异

Historical simulation captures real-world fat tails (kurtosis = 7.19 vs normal = 3.0), leading to **higher CVaR estimates**. Monte Carlo underestimates tail risk under normality but is more flexible for scenario modeling and longer horizons.

历史模拟法捕捉真实厚尾（峰度7.19 vs 正态3.0），因此CVaR估计更高。蒙特卡洛在正态假设下低估尾部风险，但在情景建模和更长期限上更灵活。

## Data Sources

All data fetched via [AKShare](https://github.com/akfamily/akshare) (free, no API key required).

## License

MIT

## Author

Robert Ren (任禾) — Purdue University, B.S. Applied Statistics & Actuarial Science
