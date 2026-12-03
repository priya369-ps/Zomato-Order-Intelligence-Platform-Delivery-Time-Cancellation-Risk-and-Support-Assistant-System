# Part A — Data foundation and statistical audit

## Reproducibility and protocol

Run `python scripts/partA_clean_and_audit.py` from the repository root. The raw orders were read with `keep_default_na=False, na_values=['']` so the literal `NA` weather values remain text until cleaning step 2. The cleaned data were split before exploratory statistics using an 80/20 shuffled split, seed 42, stratified on `cancelled`. Every fence, imputation value, exploratory statistic, and hypothesis test below uses the training split only; the test split is used only to receive the training-derived outlier flags and imputation values.

Reference environment: pandas 2.3.3, NumPy 1.26.4. Cleaned row count: **11,960**.

## Cleaning log

| Stage | Rows | Missing cells (distance_km, prep_time_min, rider_load, weather) |
| --- | --- | --- |
| Raw input | 12400 | 1245 |
| 1. Remove exact duplicates | 12000 | 1200 |
| 2. Standardise strings | 12000 | 1440 |
| 3. Correct types | 12000 | 1440 |
| 4. Remove impossible values | 11960 | 1437 |
| Outlier flagging — train (train-derived fences) | 9568 | 1148 |
| Outlier flagging — test (same train-derived fences) | 2392 | 289 |
| Imputation — train | 9568 | 0 |
| Imputation — test | 2392 | 0 |

The training IQR fences for `order_value_inr` are **-589** and **2059**. They flag 124 training rows and 30 test rows. Flags are retained as `is_value_outlier`; no rows are removed or capped at this stage.

## Training/test split and joins

Training rows: 9,568; test rows: 2,392. The split is stratified on `cancelled` and is performed before any descriptive statistics or train-derived transformation. Restaurants and customers were left-joined to the imputed training orders using `_merge_restaurant` and `_merge_customer`; both indicators contain zero `left_only` rows. The customer `city` duplicate was dropped before joining.

### Mean delivery time, order count, and cancellation rate by city and weather

| City | Weather | Mean delivery (min) | Orders | Cancellation rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683 | 1332 | 0.0593093 |
| Bengaluru | rain | 57.9879 | 420 | 0.052381 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.164286 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732357 |
| Mumbai | rain | 58.1499 | 431 | 0.0742459 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.134409 |
| Delhi | clear | 51.3877 | 1304 | 0.0521472 |
| Delhi | rain | 57.2132 | 409 | 0.0464548 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.134228 |
| Hyderabad | clear | 51.418 | 1249 | 0.0568455 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630137 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.117647 |
| Pune | clear | 51.6214 | 1372 | 0.0510204 |
| Pune | rain | 57.2152 | 428 | 0.0560748 |
| Pune | heavy_rain | 67.6938 | 162 | 0.160494 |

### Percentage of orders over 60 minutes by city

| City | Orders over 60 min (%) |
| --- | --- |
| Bengaluru | 30.2854 |
| Mumbai | 30.1085 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Pune | 30.0204 |

## NumPy verification

The following calculations use Boolean masks and NumPy axis reductions (no Python loop over rows). The pandas and NumPy values agree within 1e-6.

Maximum absolute difference, per-city percentage: **0**.
Maximum absolute difference, 5×3 mean-time matrix: **1.07e-13**.

## Exploratory analysis (training set only)

Skewness before and after `log1p` transformation:

| Feature | Raw skewness | log1p skewness |
| --- | --- | --- |
| delivery_time_min | 0.71726 | -0.0730065 |
| order_value_inr | 10.5778 | 0.674052 |

Three numeric input features with the largest absolute Pearson correlation to `delivery_time_min`:

| Feature | Pearson correlation |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.19145 |

Data-quality defects are counted on the deduplicated raw rows; counts can overlap across dimensions.

| Dimension | Concrete defect | Affected rows | Cleaning step |
| --- | --- | --- | --- |
| Accuracy | Zero-item or negative-distance orders | 40 | Step 4: remove impossible values |
| Completeness | Missing cells plus weather='NA' text (1165 rows have blank cells) | 1382 | Step 2: convert weather text NA to missing; retain other missing data for imputation |
| Consistency | Mixed timestamp formats, non-canonical city strings, or INR-formatted values | 4408 | Steps 2 and 3: standardise strings and parse explicit types |
| Timeliness | Timestamps outside 2026-01-01 through 2026-04-30 or after audit run time | 0 | None found in the generated period |

## Hypothesis tests (imputed training set only)

### 1. Clear versus rain delivery times

Shapiro–Wilk on independent random samples of 500: clear W=0.965823, p=2.17467e-09; rain W=0.982344, p=9.23174e-06. At α=0.05, at least one sample rejects normality, so the selected comparison is **Mann–Whitney U test**.

| H0 | H1 | Test statistic | p-value | α | Decision |
| --- | --- | --- | --- | --- | --- |
| Clear and rain delivery-time distributions have the same location. | Their locations differ. | 89128.5 (Mann–Whitney U test) | 3.99596e-15 | 0.05 | Reject H0: weather groups differ statistically in delivery time; operations should not assume the same delivery-time distribution for clear and rainy conditions. |

### 2. Delivery time across cities

Kruskal–Wallis test was chosen using the normality result above.

| H0 | H1 | Test statistic | p-value | α | Decision |
| --- | --- | --- | --- | --- | --- |
| The five city delivery-time distributions have the same location. | At least one city distribution has a different location. | 2.99359 | 0.558898 | 0.05 | Fail to reject H0: there is insufficient evidence that delivery-time distributions differ by city. |

### 3. Payment mode and cancellation

Observed frequencies:

| Payment mode | Completed (0) | Cancelled (1) |
| --- | --- | --- |
| upi | 4653 | 245 |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| Payment mode | Completed (0) | Cancelled (1) |
| --- | --- | --- |
| upi | 4577.54 | 320.459 |
| card | 1810.27 | 126.731 |
| cod | 1701.86 | 119.142 |
| wallet | 852.331 | 59.6689 |

| H0 | H1 | Test statistic (df) | p-value | α | Decision |
| --- | --- | --- | --- | --- | --- |
| Payment mode and cancellation are independent. | Payment mode and cancellation are associated. | 182.225 (3) | 2.91723e-39 | 0.05 | Reject H0: payment mode and cancellation are associated in the training data. |

A significant association does not establish that payment mode causes cancellation: customer, order, and operational factors may confound the relationship, and this observational test does not randomise payment mode.

### 4. 95% confidence interval for mean delivery time

Training mean = 53.9166 minutes; sample standard deviation = 14.5575; n = 9,568; 95% interval = **[53.6249, 54.2083] minutes** using x̄ ± 1.96 × s/√n.

A 95% confidence procedure would contain the true population mean in 95% of repeated samples constructed this way; it does not mean there is a 95% probability that this fixed interval contains the mean.

For test 1, a Type I error is concluding that clear and rain delivery times differ when they do not; a Type II error is failing to detect a real difference.
