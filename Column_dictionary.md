# Column dictionary — `food_price_dataset_2016_2022.csv`

This file explains all **145 columns** of the dataset, in column order.

- **Full panel:** `food_price_dataset_2016_2022.csv` has 49,673 rows (one row per series per month, Jan 2016 to Dec 2023).
- **Labeled file:** `food_price_dataset_2016_2022_labeled.csv` has the same 145 columns and the 32,873 rows where `spike_next` is not empty.
- **Row meaning:** one price series (market × commodity × price type) in one month. Call this month **t**.
- **No look-ahead:** every rolling window and lag ends at month t or earlier. The only next-month value is the target `spike_next` (and the old `jump_next`), which is the answer to predict.
- **Sources:**
  - **WFP** = WFP Global Food Prices (HDX), files in `Data/`.
  - **World Bank** = World Bank country metadata, cached in `cache/worldbank_countries.csv`.
  - **Open-Meteo** = Open-Meteo Historical Weather API, cached in `cache/weather_monthly.csv`.
  - **Derived** = calculated in `build_dataset.py` from the sources.
- `min N` means the rolling value needs at least N non-empty months; otherwise it is empty.

---

## 1. Price, returns and the old jump target (columns 1–15)

| # | Column | What it contributes | Source and calculation |
|---|---|---|---|
| 1 | `month` | Time key of the row. Used for the train/test split and all time windows. | WFP `date` (first day of the month), monthly. |
| 2 | `price` | Local-currency price of the series. Base of all price features. | WFP monthly mean of `price`. A 1-month gap is filled by linear interpolation on the log price; longer gaps stay empty. |
| 3 | `filled` | Marks prices that were filled, so filled values can be audited. | 1 if `price` was filled for a 1-month gap; 0 if the price was observed. |
| 4 | `ret` | Monthly log price change. Main short-term price signal. | `ln(price_t) − ln(price_{t−1})`. |
| 5 | `ret_lag1` | Price change one month earlier. | `ret` at t−1. |
| 6 | `ret_lag2` | Price change two months earlier. | `ret` at t−2. |
| 7 | `ret_lag3` | Price change three months earlier. | `ret` at t−3. |
| 8 | `ret_3m` | Three-month log price change. | `ln(price_t) − ln(price_{t−3})`. |
| 9 | `ret_6m` | Six-month log price change. | `ln(price_t) − ln(price_{t−6})`. |
| 10 | `vol_6m` | Recent price volatility. | Standard deviation of `ret` over t−5 to t (min 4). |
| 11 | `vol_12m` | One-year price volatility. | Standard deviation of `ret` over t−11 to t (min 8). |
| 12 | `price_vs_12m` | How far the price is above or below its 1-year average (log scale). | `ln(price_t) − mean(ln(price) over t−11 to t)` (min 8). |
| 13 | `spike_thr` | Threshold for the old one-month jump target. | `max(mean(ret) + 2 × sd(ret), 0.10)` over the past 12 months ending at t (min 8). |
| 14 | `jump_next` | Old one-month jump target (kept for comparison only). Not used for model training. | 1 if `ret` at t+1 > `spike_thr` at t; 0 otherwise; empty if either is missing. |
| 15 | `spike_now` | Old measure of "price jumped this month". Used as a history feature. | 1 if `ret_t` > `spike_thr` at t−1; 0 otherwise; empty if either is missing. |

## 2. Identifiers and metadata (columns 16–29)

| # | Column | What it contributes | Source and calculation |
|---|---|---|---|
| 16 | `series_id` | Unique text key of one price series. Used to group lags and rolling windows. | Joined text: `countryiso3|admin1|market|commodity|unit|pricetype|currency|commodity_group`. Derived. |
| 17 | `lat` | Market latitude. Defines the weather location. | WFP `latitude`, mean for the series. |
| 18 | `lon` | Market longitude. Defines the weather location. | WFP `longitude`, mean for the series. |
| 19 | `countryiso3` | Country key for joins and country peer features. | WFP `countryiso3`. |
| 20 | `admin1` | First-level region or state of the market. | WFP `admin1`; empty text if none. |
| 21 | `market` | Market name. Label only. | WFP `market`. |
| 22 | `commodity` | Cleaned commodity group (for example `Rice`, `Wheat flour`). | WFP `commodity` with the quality text in brackets removed. |
| 23 | `unit` | Price unit (for example `KG`). Label only. | WFP `unit`. |
| 24 | `pricetype` | Retail or Wholesale. Categorical model feature. | WFP `pricetype`. Other types are removed. |
| 25 | `currency` | Local currency code. Label only. | WFP `currency`. |
| 26 | `country_name` | Country name for tables and grouping. | World Bank `name`. |
| 27 | `region` | World Bank region. Used for region peer features. | World Bank `region`. |
| 28 | `income_group` | World Bank income group. Used for fairness checks. | World Bank `incomeLevel` (Low, Lower middle, Upper middle, High). |
| 29 | `commodity_variant` | Original WFP commodity name with quality variant. Traces the cleaned group back to WFP. | WFP `commodity` before cleaning. |

## 3. Exchange rate and weather (columns 30–37)

| # | Column | What it contributes | Source and calculation |
|---|---|---|---|
| 30 | `fx_ret_1` | Monthly change in the implied exchange rate (local currency per USD). | WFP: `fx = price / usdprice`, country-currency median each month; `fx_ret_1 = ln(fx_t) − ln(fx_{t−1})`. 1-month gaps filled. |
| 31 | `fx_ret_3` | Three-month change in the implied exchange rate. | `ln(fx_t) − ln(fx_{t−3})`. |
| 32 | `fx_vol_6` | Recent exchange-rate volatility. | Standard deviation of `fx_ret_1` over the past 6 months ending at t (min 4). |
| 33 | `glat` | Weather grid latitude of the market. | `lat` rounded to the nearest 0.5°. |
| 34 | `glon` | Weather grid longitude of the market. | `lon` rounded to the nearest 0.5°. |
| 35 | `rain_z` | Rainfall anomaly vs normal for that calendar month. | Open-Meteo daily precipitation summed by month. `(precip − mean of same calendar month in training period) / sd`, clipped to ±4. |
| 36 | `rain_z_3m` | Smoothed rainfall anomaly. | Mean of `rain_z` over the 3 months ending at t (min 2). |
| 37 | `temp_z` | Temperature anomaly vs normal for that calendar month. | Open-Meteo daily mean 2 m temperature averaged by month. Same z-score rule as `rain_z`, clipped to ±4. |

## 4. Calendar and split (columns 38–42)

| # | Column | What it contributes | Source and calculation |
|---|---|---|---|
| 38 | `year` | Calendar year. Used for EDA and by-year checks. | Year of `month`. |
| 39 | `month_num` | Month number 1–12. Used for EDA seasonality. | Month of `month`. |
| 40 | `month_sin` | Seasonal cycle, sine part. Model feature. | `sin(2π × month_num / 12)`. |
| 41 | `month_cos` | Seasonal cycle, cosine part. Model feature. | `cos(2π × month_num / 12)`. |
| 42 | `period` | Train or test label. | `train` if `month` ≤ Dec 2022, else `test`. |

## 5. Own price history and exchange-rate history (columns 43–73)

| # | Column | What it contributes | Source and calculation |
|---|---|---|---|
| 43 | `ret_l1` | Price change one month earlier. Model feature. | `ret` at t−1. Same values as `ret_lag1`. |
| 44 | `ret_l2` | Price change two months earlier. | `ret` at t−2. Same values as `ret_lag2`. |
| 45 | `ret_l3` | Price change three months earlier. | `ret` at t−3. Same values as `ret_lag3`. |
| 46 | `ret_l6` | Price change six months earlier. | `ret` at t−6. |
| 47 | `spike_now_l1` | Old jump flag one month earlier. | `spike_now` at t−1. |
| 48 | `spike_now_l2` | Old jump flag two months earlier. | `spike_now` at t−2. |
| 49 | `spike_now_l3` | Old jump flag three months earlier. | `spike_now` at t−3. |
| 50 | `spike_now_l6` | Old jump flag six months earlier. | `spike_now` at t−6. |
| 51 | `spike_thr_l1` | Old jump threshold one month earlier. | `spike_thr` at t−1. |
| 52 | `spike_thr_l3` | Old jump threshold three months earlier. | `spike_thr` at t−3. |
| 53 | `ret_max_6` | Largest monthly change in the last 6 months. | Maximum of `ret` over t−6 to t−1 (min 3). |
| 54 | `ret_min_6` | Smallest monthly change in the last 6 months. | Minimum of `ret` over t−6 to t−1 (min 3). |
| 55 | `ret_std_3` | Very recent price volatility. | Standard deviation of `ret` over t−3 to t−1 (min 2). |
| 56 | `spike_cnt_6` | Number of old jump months in the last 6 months. | Sum of `spike_now` over t−6 to t−1 (min 3). |
| 57 | `spike_cnt_12` | Number of old jump months in the last 12 months. | Sum of `spike_now` over t−12 to t−1 (min 6). |
| 58 | `ret_12m_sum` | Total price change over the last 12 months before t. | Sum of `ret` over t−12 to t−1 (min 6). |
| 59 | `thr_rel` | Old threshold compared with normal volatility. | `spike_thr_t / (vol_12m_t + 0.0001)`. |
| 60 | `thr_gap` | How far current change is below the old threshold. | `spike_thr_t − ret_t`. |
| 61 | `ret_over_thr` | Current change as a multiple of the old threshold. | `ret_t / spike_thr_t`; empty if threshold is 0. |
| 62 | `fx_ret_1_l1` | Exchange-rate change one month earlier. | `fx_ret_1` at t−1. |
| 63 | `fx_ret_1_l2` | Exchange-rate change two months earlier. | `fx_ret_1` at t−2. |
| 64 | `fx_ret_1_l3` | Exchange-rate change three months earlier. | `fx_ret_1` at t−3. |
| 65 | `fx_ret_6` | Exchange-rate change over the last 6 months. | Sum of `fx_ret_1` over t−5 to t (min 4). |
| 66 | `fx_ret_12` | Exchange-rate change over the last 12 months. | Sum of `fx_ret_1` over t−11 to t (min 8). |
| 67 | `fx_abs_1` | Size of this month's exchange-rate move. | Absolute value of `fx_ret_1`. |
| 68 | `fx_abs_l1` | Size of last month's exchange-rate move. | Absolute value of `fx_ret_1` at t−1. |
| 69 | `rain_z_l1` | Rainfall anomaly one month earlier. | `rain_z` at t−1. |
| 70 | `rain_z_l2` | Rainfall anomaly two months earlier. | `rain_z` at t−2. |
| 71 | `temp_z_l1` | Temperature anomaly one month earlier. | `temp_z` at t−1. |
| 72 | `temp_z_l2` | Temperature anomaly two months earlier. | `temp_z` at t−2. |
| 73 | `rain_z_3m_l1` | Smoothed rainfall anomaly one month earlier. | `rain_z_3m` at t−1. |

## 6. Time index and peer/global signals (columns 74–100)

Leave-one-out (LOO) mean means: the mean over the other series in the same group and same month, without the current series.

| # | Column | What it contributes | Source and calculation |
|---|---|---|---|
| 74 | `t_index` | Linear time trend. | `(year − 2016) × 12 + month_num`. |
| 75 | `cc_ret_others` | Price change in the same country and commodity, other markets. | LOO mean of `ret` by `countryiso3` and `commodity`, same month t. |
| 76 | `cc_spike_others` | Old jump share in the same country and commodity, other markets. | LOO mean of `spike_now` by `countryiso3` and `commodity`, same month t. |
| 77 | `cc_ret_l1` | Last month's same-country-commodity price change. | `cc_ret_others` at t−1. |
| 78 | `cc_spike_l1` | Last month's same-country-commodity jump share. | `cc_spike_others` at t−1. |
| 79 | `cty_ret_others` | Price change in the same country, other commodities. | LOO mean of `ret` by `countryiso3`, same month t. |
| 80 | `cty_spike_others` | Old jump share in the same country, other commodities. | LOO mean of `spike_now` by `countryiso3`, same month t. |
| 81 | `cty_ret_l1` | Last month's same-country price change. | `cty_ret_others` at t−1. |
| 82 | `cty_spike_l1` | Last month's same-country jump share. | `cty_spike_others` at t−1. |
| 83 | `comm_ret_others` | Price change of the same commodity in other countries. | LOO mean of `ret` by `commodity`, same month t. |
| 84 | `comm_spike_others` | Old jump share of the same commodity in other countries. | LOO mean of `spike_now` by `commodity`, same month t. |
| 85 | `comm_ret_l1` | Last month's commodity price change elsewhere. | `comm_ret_others` at t−1. |
| 86 | `comm_spike_l1` | Last month's commodity jump share elsewhere. | `comm_spike_others` at t−1. |
| 87 | `reg_ret_others` | Price change in the same region and commodity, other countries. | LOO mean of `ret` by `region` and `commodity`, same month t. |
| 88 | `reg_spike_others` | Old jump share in the same region and commodity. | LOO mean of `spike_now` by `region` and `commodity`, same month t. |
| 89 | `reg_ret_l1` | Last month's region-commodity price change. | `reg_ret_others` at t−1. |
| 90 | `reg_spike_l1` | Last month's region-commodity jump share. | `reg_spike_others` at t−1. |
| 91 | `glob_ret` | Global (all-series) median price change in month t. | Median of `ret` across all rows in the same month. |
| 92 | `glob_spike_share` | Global share of series in an old jump in month t. | Mean of `spike_now` across all rows in the same month. |
| 93 | `glob_ret_l1` | Last month's global median price change. | The series' `glob_ret` value at t−1. |
| 94 | `glob_spike_l1` | Last month's global jump share. | The series' `glob_spike_share` value at t−1. |
| 95 | `ret_vs_cc` | Own price change vs same country-commodity peers. | `ret − cc_ret_others`. |
| 96 | `ret_vs_cty` | Own price change vs same-country peers. | `ret − cty_ret_others`. |
| 97 | `cc_spike_others_roll3` | 3-month smoothed same country-commodity jump share. | Mean of `cc_spike_others` over t−2 to t (min 2). |
| 98 | `cty_spike_others_roll3` | 3-month smoothed same-country jump share. | Mean of `cty_spike_others` over t−2 to t (min 2). |
| 99 | `glob_spike_share_roll3` | 3-month smoothed global jump share. | Mean of `glob_spike_share` over t−2 to t (min 2). |
| 100 | `cty_ret_others_roll3` | 3-month smoothed same-country price change. | Mean of `cty_ret_others` over t−2 to t (min 2). |

## 7. Year-on-year inflation, smoothing and the spike target (columns 101–145)

Main definitions:

- `yoy` = year-on-year log price change.
- `yoy3` = 3-month mean of `yoy`. `yoy6` = 6-month mean of `yoy`.
- Spike state at month **s**: `yoy6_s > yoy6_ma_s + 1 × yoy6_sd_s`, where `yoy6_ma_s` and `yoy6_sd_s` are the mean and standard deviation of `yoy6` over the 36 months before s (t−36 to t−1, min 12 values).
- The 12-month warm-up is why labels start in **June 2018**: 12 months of prices give `yoy` (Jan 2017), 6 values give `yoy6` (Jun 2017), and 12 values of `yoy6` give the threshold (Jun 2018).

| # | Column | What it contributes | Source and calculation |
|---|---|---|---|
| 101 | `log_price` | Log price. Base of all inflation features. | `ln(price)`. |
| 102 | `yoy` | Year-on-year log price change (annual inflation in log points). | `log_price_t − log_price_{t−12}`. |
| 103 | `yoy_l1` | Year-on-year change one month earlier. | `yoy` at t−1. |
| 104 | `yoy_l2` | Year-on-year change two months earlier. | `yoy` at t−2. |
| 105 | `yoy_l3` | Year-on-year change three months earlier. | `yoy` at t−3. |
| 106 | `yoy_ma36` | The series' own normal year-on-year inflation. | Mean of `yoy` over t−36 to t−1 (min 16). |
| 107 | `yoy_sd36` | Normal spread of year-on-year inflation. | Standard deviation of `yoy` over t−36 to t−1 (min 16). |
| 108 | `yoy_z` | Standardised year-on-year inflation. Top model feature. | `(yoy_t − yoy_ma36) / yoy_sd36`. |
| 109 | `yoy3` | 3-month mean year-on-year inflation. | Mean of `yoy` over t−2 to t (all 3 months needed). |
| 110 | `yoy3_ma` | The series' own normal 3-month inflation. | Mean of `yoy3` over t−36 to t−1 (min 12). |
| 111 | `yoy3_sd` | Normal spread of 3-month inflation. | Standard deviation of `yoy3` over t−36 to t−1 (min 12). |
| 112 | `yoy3_z` | Standardised 3-month inflation. Top model feature. | `(yoy3_t − yoy3_ma) / yoy3_sd`. |
| 113 | `yoy3_l1` | `yoy3` one month earlier. | `yoy3` at t−1. |
| 114 | `yoy3_l2` | `yoy3` two months earlier. | `yoy3` at t−2. |
| 115 | `yoy3_l3` | `yoy3` three months earlier. | `yoy3` at t−3. |
| 116 | `yoy3_l6` | `yoy3` six months earlier. | `yoy3` at t−6. |
| 117 | `yoy3_l12` | `yoy3` twelve months earlier. | `yoy3` at t−12. |
| 118 | `yoy6` | 6-month mean year-on-year inflation. Core of the target. | Mean of `yoy` over t−5 to t (all 6 months needed). |
| 119 | `yoy6_ma` | The series' own normal 6-month inflation (threshold centre). | Mean of `yoy6` over t−36 to t−1 (min 12). |
| 120 | `yoy6_sd` | Normal spread of `yoy6` (threshold width). | Standard deviation of `yoy6` over t−36 to t−1 (min 12). |
| 121 | `yoy6_z` | Standardised `yoy6`. Top model feature. | `(yoy6_t − yoy6_ma) / yoy6_sd`. |
| 122 | `yoy6_l1` | `yoy6` one month earlier. | `yoy6` at t−1. |
| 123 | `yoy6_l2` | `yoy6` two months earlier. | `yoy6` at t−2. |
| 124 | `yoy6_l3` | `yoy6` three months earlier. | `yoy6` at t−3. |
| 125 | `yoy6_l6` | `yoy6` six months earlier. | `yoy6` at t−6. |
| 126 | `yoy6_l12` | `yoy6` twelve months earlier. | `yoy6` at t−12. |
| 127 | `sma3` | 3-month mean log price (short trend). | Mean of `log_price` over t−2 to t. |
| 128 | `sma3_l1` | Short trend one month earlier. | `sma3` at t−1. |
| 129 | `sma3_slope` | Change in the 3-month trend over 3 months. | `sma3_t − sma3_{t−3}`. |
| 130 | `sma6` | 6-month mean log price. | Mean of `log_price` over t−5 to t. |
| 131 | `sma6_l1` | 6-month trend one month earlier. | `sma6` at t−1. |
| 132 | `sma6_slope` | Change in the 6-month trend over 3 months. | `sma6_t − sma6_{t−3}`. |
| 133 | `sma12` | 12-month mean log price. | Mean of `log_price` over t−11 to t. |
| 134 | `sma12_l1` | 12-month trend one month earlier. | `sma12` at t−1. |
| 135 | `sma12_slope` | Change in the 12-month trend over 3 months. | `sma12_t − sma12_{t−3}`. |
| 136 | `sma24` | 24-month mean log price (long trend). | Mean of `log_price` over t−23 to t. |
| 137 | `sma24_l1` | 24-month trend one month earlier. | `sma24` at t−1. |
| 138 | `sma24_slope` | Change in the 24-month trend over 3 months. | `sma24_t − sma24_{t−3}`. |
| 139 | `sma3_sma24_gap` | Short trend vs long trend. | `sma3 − sma24`. |
| 140 | `sma6_sma24_gap` | Medium trend vs long trend. | `sma6 − sma24`. |
| 141 | `z12` | Price deviation from its 1-year mean, in standard deviations. | `(log_price_t − sma12_t) / sd(log_price over t−11 to t)` (min 8). |
| 142 | `z12_l1` | Price deviation one month earlier. | `z12` at t−1. |
| 143 | `yoy6_thr_at_t` | Spike threshold known at month t. Used for the target and persistence baseline. | `yoy6_ma_t + 1 × yoy6_sd_t`. |
| 144 | `spike_state_now` | Is the series in spike state at month t? Used by the persistence baseline. | 1 if `yoy6_t > yoy6_thr_at_t`; 0 otherwise; empty if either is missing. |
| 145 | `spike_next` | **Target.** Is the series in spike state next month? | 1 if `yoy6` at t+1 > `yoy6_thr_at_t`; 0 otherwise; empty if `yoy6` at t+1 or the threshold is missing. Rows with an empty target are excluded from the labeled file. |

---

## Notes for the viva

- **Which columns are the target?** `spike_next` is the model target. `jump_next` is the old target and is only kept for comparison. `spike_state_now` is the current state and is used by the persistence baseline.
- **Which columns are features?** The notebook defines 118 numeric and 5 categorical features: `TREND`, `SEASON`, `FX`, `WEATHER`, `OWN`, `PEER` and `NEW` (see `DS341_Project.ipynb`, cell 15). IDs such as `series_id`, `market`, `country_name` and `commodity_variant` are labels, not model features.
- **Why are some columns duplicated?** `ret_lag1`/`ret_l1` and `ret_lag2`/`ret_l2` hold the same values. `ret_lag3` and `ret_l3` match except in 89 labeled rows where the series has a missing month. The `ret_lag*` group comes from the early price block (built on a full calendar grid); the `ret_l*` group comes from the model's own-history block (built on the series' available rows). Kept for clarity of the code; they are harmless.
- **Missing months in a series:** 261 of 560 series have at least one month with no row (a price gap longer than one month). Lags, rolling windows and shifts in columns 43–145 count over the series' available rows, not the calendar. So for these series a "lag N" or "past N months" window can reach back more than N calendar months. The same applies to `spike_next`: its "next month" is the next available row. In 224 labeled rows the next calendar month is missing, so the label compares with a later month. For series with no gaps, row steps and calendar months are the same.
- **Empty values:** `spike_next` is empty for warm-up months (Jan 2016 – May 2018), for a few series with late start or price gaps (to Apr 2021), and for Dec 2023 (no next month). These rows are dropped before modeling and are not in the labeled CSV. A few feature columns are empty in labeled rows (for example rain features); the model pipeline fills them with the training median.
