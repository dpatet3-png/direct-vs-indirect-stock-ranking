# Direct vs. Indirect Stock Ranking with Machine Learning

### Evidence from the Indian Equity Market, 2017–2026

[Versione italiana](README.it.md)

## 1. Overview

This empirical research project compares two machine learning approaches to equity selection in the Indian market. The direct approach forecasts future stock returns; the indirect approach estimates relative equity valuations and uses the resulting valuation discrepancies to rank stocks.

Both approaches use LightGBM, the same set of financial predictors and the same final evaluation universe. The experiment also examines whether optimizing hyperparameters for ranking performance improves upon default hyperparameters.

## 2. Research questions

1. Does direct return prediction produce stronger stock-ranking signals and portfolio performance than indirect relative valuation?
2. Does optimizing hyperparameters for ranking performance improve either approach relative to its default configuration?

The comparison concerns complete stock-ranking approaches, not only alternative regression targets, since their training designs differ.

## 3. Literature and research positioning

The direct approach builds on the empirical asset-pricing literature, particularly Gu, Kelly and Xiu (2020) and Fieberg et al. (2023), which examine machine learning for cross-sectional return prediction. International evidence is also provided by Cakici et al. (2023).

The indirect approach draws on Geertsema and Lu (2023), who estimate contemporaneous valuation multiples from peer companies using machine learning. Their cross-sectional valuation framework motivates the annual cross-fitting design used here.

This project adapts these ideas to the Indian equity market, annual portfolio formation and a common ranking-based evaluation framework. It is not an exact replication of the cited studies.

## 4. Data

The primary source is **Orbis (Moody's / Bureau van Dijk)**. Both accounting and market information are used. The NIFTY 500 price index, converted to USD, supplies the market returns used to estimate beta.

| Dataset characteristic | Value |
|---|---:|
| Initial records | 20,136 |
| Initial distinct companies | 8,018 |
| Companies after consolidation and deduplication | 7,352 |
| Balanced cleaning panel | 66,168 firm-years |
| Final modelling sample | 30,821 firm-years |
| Distinct companies in modelling sample | 4,847 |
| Numerical predictors | 84 |
| Categorical predictors | 3 |
| Total predictors | 87 |

| Period | Dates |
|---|---|
| Fiscal-year labels | 2016–2024 |
| Aligned fiscal year-ends | March 2017–March 2025 |
| Annual formation dates | June 2017–June 2025 |
| Development formation years | 2017–2021 |
| Evaluation formation years | 2022–2025 |
| Evaluation holding periods | June 2022–June 2026 |

Consolidated accounts are retained, with C1 preferred to C2 (see OECD, 2024). Within duplicate records of the same type, the lowest original record index is retained. Annual values with missing or incompatible closing dates are invalidated. An assumed three-month reporting lag separates the March fiscal year-end from June portfolio formation.

The modelling dataset retains observations with positive June market capitalization or a positive initial stock price, regardless of future target availability.

## 5. Methodology

### 5.1 Targets and ranking signals

| | Direct approach | Indirect approach |
|---|---|---|
| Regression target | Next 12-month USD price return | Log June market-to-book ratio |
| Ranking signal | Predicted return | Predicted minus observed log M2B |
| Interpretation | Higher expected price return | Larger estimated relative undervaluation |

$$
R_{i,t+12} = \frac{P_{i,t+12}}{P_{i,t}} - 1
$$

$$
y_{i,t}^{indirect}=\ln\left(\frac{\mathrm{MarketCap}_{i,t}}{\mathrm{BookEquity}_{i,t}}\right),
\qquad s_{i,t}=\widehat{y}_{i,t}-y_{i,t}
$$

The indirect target requires positive market capitalization and book equity. A positive mispricing signal represents potential relative undervaluation, not necessarily deviation from intrinsic fair value.

### 5.2 Feature engineering and training

The 87 predictors cover accounting fundamentals, historical growth, market characteristics, industry classifications and peer-relative measures. Market predictors use prices and capitalization up to March; industry measures exclude the focal firm and require at least five valid peers. Feature definitions and adaptations are documented in the feature dictionary.

All configurations use LightGBM gradient-boosted trees and Huber loss (alpha = 0.9). No preliminary feature selection, imputation, scaling or winsorization is applied. Categorical variables are handled natively.

Two configurations are evaluated for each approach: default hyperparameters (with the common Huber objective and reproducibility settings) and independently optimized hyperparameters. Optuna uses 50 TPE trials per approach to maximize mean annual Spearman Information Coefficient (IC), with the number of trees included in the search.

### 5.3 Validation and evaluation

| Stage | Direct | Indirect |
|---|---|---|
| Development | Four expanding-window validation years (2018–2021) | Annual five-fold cross-validation (2017–2021) |
| Evaluation | Annual expanding-window refits (2022–2025), using matured historical returns | Five-fold cross-fitting among contemporaneous firms in each evaluation year |

The optimized hyperparameters remain fixed throughout evaluation. Training eligibility is specific to each target. All ranking comparisons use the same evaluable firms in each year. Indirect predictions are out-of-fold in the cross-section, rather than forecasts based exclusively on past years.

### 5.4 Portfolio construction and metrics

At each June formation date, stocks in the common eligible universe are ranked into five equal-weight portfolios using each model's signal. Membership is fixed during the subsequent 12-month holding period. The benchmark is the equal-weight portfolio of all eligible stocks, **not the NIFTY 500**.

The evaluation reports target-specific MAE, RMSE and R², as well as mean annual Spearman IC, ICIR (mean IC divided by its annual sample standard deviation), Q5–Q1 return spreads, long-only Q5 returns, CAGR and benchmark-relative Information Ratio.

Portfolio returns use available USD price observations without imputation. Dividends, trading costs and short-selling costs are excluded.

## 6. Results

Final evaluation: four annual formation dates (2022–2025), with holdings ending in June 2026.

| Metric | Direct optimized | Direct default | Indirect optimized | Indirect default | Benchmark |
|---|---:|---:|---:|---:|---:|
| Mean Spearman IC | **0.1051** | 0.0897 | 0.0424 | -0.0036 | — |
| ICIR | **1.6709** | 1.4184 | 0.4706 | -0.1042 | — |
| Positive IC years | 100% | 100% | 75% | 25% | — |
| Mean Q5–Q1 spread | **36.30%** | 36.01% | 17.27% | 5.30% | — |
| Q5 cumulative return | **364.67%** | 361.12% | 255.75% | 233.11% | 162.96% |
| CAGR | **46.82%** | 46.54% | 37.34% | 35.10% | 27.34% |
| Information Ratio | **2.1767** | 1.8224 | 1.4192 | 1.0961 | — |

The benchmark's cumulative return and CAGR refer to the full eligible universe, rather than a quintile. All statistics are descriptive.

### Average annual returns by quintile

![Average annual returns by quintile](figures/quintile_returns.png)

### Cumulative long-only performance

![Cumulative long-only performance, initial value 100 USD](figures/cumulative_performance.png)

## 7. Discussion

The direct approach achieved the best ranking performance in this sample. Its optimized specification improved mean IC and ICIR relative to the default configuration, although the difference in long-only CAGR was modest.

The indirect approach displayed a notable divergence between valuation accuracy and ranking performance. Default and optimized indirect models achieved pooled R² values of 0.9089 and 0.0399, respectively. Optimization selected a single tree with a low learning rate. A subsequent diagnostic comparison showed that the optimized mispricing signal was almost perfectly inversely correlated with observed log M2B, and its mean IC (0.0424) was nearly identical to a simple low-M2B signal (0.0427).

Thus, improving the ranking objective need not improve relative valuation. The original hyperparameter search and evaluation design were retained after observing these findings. The low-M2B comparison is a post-evaluation diagnostic, not an additional pre-specified portfolio strategy.

## 8. Limitations

- Orbis is a retrospective database: fiscal-year alignment and reporting-lag assumptions cannot guarantee that all information was available at formation. Historical listing eligibility is approximated using observed market data, and survivorship or revision bias cannot be ruled out.
- Missing holding-period prices may bias realized returns. Monthly performance uses available-case prices and may reflect a changing subset of holdings rather than a fully executable net asset value.
- Returns are USD price returns, not total shareholder returns. Corporate-action adjustments cannot be independently verified; costs and liquidity constraints are omitted.
- The evaluation contains only four annual periods. No statistically reliable evidence of general outperformance or causal effect is established.
- The approaches differ in training design as well as regression target; results cannot be attributed exclusively to target choice.

## 9. Repository structure

| Notebook | Purpose |
|---|---|
| [01_data_cleaning.ipynb](notebooks/01_data_cleaning.ipynb) | Data inspection, cleaning and firm-year panel construction |
| [02_feature_engineering.ipynb](notebooks/02_feature_engineering.ipynb) | Targets, accounting, market and industry predictors |
| [03_model_development.ipynb](notebooks/03_model_development.ipynb) | Validation, Optuna optimization and fixed model configurations |
| [04_model_evaluation.ipynb](notebooks/04_model_evaluation.ipynb) | Predictions, ranking metrics and portfolio backtesting |

## 10. Reproducibility and data availability

The project uses Python, Jupyter, pandas, NumPy, PyArrow (Parquet), SciPy, scikit-learn, LightGBM, Optuna and Matplotlib.

The notebooks use paths relative to the `notebooks/` directory. Authorized users with the corresponding data should place the following inputs in `data/raw/`:

- `raw.parquet`: merged Orbis export containing identifiers, consolidated financial statements, annual market information, June market capitalization and monthly USD closing prices.
- `market_benchmark.parquet`: monthly NIFTY 500 USD price index with a date index and column named `NIFTY 500 USD`.

Run notebooks 01–04 in order. Intermediate outputs are `data/processed/cleaned.parquet`, `data/processed/modelling.parquet` and `data/processed/model_configurations.json`. Trial diagnostics are written to `models/optimization_results.parquet` and final firm-level predictions to `results/out_of_sample_predictions.parquet`.

**Data availability:** Orbis data and firm-level derivatives are proprietary and are not distributed with this repository. Independent reproduction requires authorized access to the underlying data and the corresponding export definitions. The published code and aggregate outputs document the implementation; they do not enable full independent replication without those inputs.

## 11. References

- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *The Review of Financial Studies*, 33(5), 2223–2273. [DOI](https://doi.org/10.1093/rfs/hhaa009)
- Geertsema, P., & Lu, H. (2023). Relative Valuation with Machine Learning. *Journal of Accounting Research*, 61(1), 329–376. [DOI](https://doi.org/10.1111/1475-679X.12464)
- Fieberg, C., et al. (2023). Machine learning techniques for cross-sectional equity returns' prediction. *OR Spectrum*, 45, 289–323. [DOI](https://doi.org/10.1007/s00291-022-00693-w)
- Cakici, N., Fieberg, C., Metko, D., & Zaremba, A. (2023). Machine learning goes global: Cross-sectional return predictability in international stock markets. *Journal of Economic Dynamics and Control*, 104725. [DOI](https://doi.org/10.1016/j.jedc.2023.104725)
- OECD (2024). *OECD Capital Market Review of Spain 2024*, Annex A. [DOI](https://doi.org/10.1787/478ec2f5-en)
- Staňková, V. (2024). (Out)smart the Peer Group in Market Comparison: Building Business Valuation Multiples by Machine Learning. European Journal of Business Science and Technology, 10(2), 156–172. [DOI](https://doi.org/10.11118/ejobsat.2024.011)
