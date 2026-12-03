"""Clean, split, and statistically audit the order dataset for Part A."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import CITY_NAMES, MISSING_COLUMNS, WEATHER_NAMES
from src.cleaning import clean_orders, flag_outliers, impute_train_test


def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(cell(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _fmt(value: float) -> str:
    return f"{value:.6g}"


def _cleaning_assertions(df: pd.DataFrame) -> None:
    assert not df.duplicated().any(), "Cleaned orders contain duplicate rows"
    assert set(df["city"].unique()) == set(CITY_NAMES), "Unexpected city values"
    assert (df["items"] >= 1).all(), "Items must be at least one"
    assert (df.loc[df["distance_km"].notna(), "distance_km"] > 0).all()
    assert df["order_ts"].notna().all(), "Some order timestamps did not parse"
    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
    ).all(), "Timestamps fall outside the generated date window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])


def _quality_counts(raw: pd.DataFrame) -> list[list[object]]:
    data = raw.drop_duplicates().copy()
    items = pd.to_numeric(data["items"], errors="coerce")
    distance = pd.to_numeric(data["distance_km"], errors="coerce")
    accuracy = int(((items <= 0) | (distance < 0)).sum())

    missing_rows = int(data[MISSING_COLUMNS].isna().any(axis=1).sum())
    weather_text_na = data["weather"].astype(str).str.strip().eq("NA")
    completeness_rows = int((data[MISSING_COLUMNS].isna().any(axis=1) | weather_text_na).sum())

    city_issue = data["city"].astype(str).str.strip().str.title().replace(
        {"Bangalore": "Bengaluru"}
    ) != data["city"].astype(str)
    date_issue = ~data["order_ts"].astype(str).str.match(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$"
    )
    value_issue = data["order_value_inr"].astype(str).str.contains(r"^\s*INR\s", case=False)
    consistency_rows = int((city_issue | date_issue | value_issue).sum())
    timestamps = data["order_ts"].astype(str).str.strip()
    year_first = timestamps.str.match(r"^\d{4}-\d{2}-\d{2} ")
    parsed_timestamps = pd.Series(pd.NaT, index=data.index, dtype="datetime64[ns]")
    parsed_timestamps.loc[year_first] = pd.to_datetime(
        timestamps.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed_timestamps.loc[~year_first] = pd.to_datetime(
        timestamps.loc[~year_first], format="%d/%m/%Y %H:%M", errors="raise"
    )
    lower_bound = pd.Timestamp("2026-01-01 00:00")
    upper_bound = pd.Timestamp("2026-04-30 23:59")
    as_of = pd.Timestamp.now()
    timeliness_rows = int(
        (
            (parsed_timestamps < lower_bound)
            | (parsed_timestamps > upper_bound)
            | (parsed_timestamps > as_of)
        ).sum()
    )
    return [
        ["Accuracy", "Zero-item or negative-distance orders", accuracy, "Step 4: remove impossible values"],
        [
            "Completeness",
            f"Missing cells plus weather='NA' text ({missing_rows} rows have blank cells)",
            completeness_rows,
            "Step 2: convert weather text NA to missing; retain other missing data for imputation",
        ],
        [
            "Consistency",
            "Mixed timestamp formats, non-canonical city strings, or INR-formatted values",
            consistency_rows,
            "Steps 2 and 3: standardise strings and parse explicit types",
        ],
        [
            "Timeliness",
            "Timestamps outside 2026-01-01 through 2026-04-30 or after audit run time",
            timeliness_rows,
            "None found in the generated period",
        ],
    ]


def _audit(raw: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, outlier_train: pd.DataFrame,
           outlier_test: pd.DataFrame, train_imputed: pd.DataFrame,
           test_imputed: pd.DataFrame, cleaning_log: list[dict[str, object]],
           lower: float, upper: float) -> str:
    report: list[str] = [
        "# Part A — Data foundation and statistical audit",
        "",
        "## Reproducibility and protocol",
        "",
        "Run `python scripts/partA_clean_and_audit.py` from the repository root. "
        "The raw orders were read with `keep_default_na=False, na_values=['']` so the literal "
        "`NA` weather values remain text until cleaning step 2. The cleaned data were split "
        "before exploratory statistics using an 80/20 shuffled split, seed 42, stratified on "
        "`cancelled`. Every fence, imputation value, exploratory statistic, and hypothesis "
        "test below uses the training split only; the test split is used only to receive the "
        "training-derived outlier flags and imputation values.",
        "",
        f"Reference environment: pandas {pd.__version__}, NumPy {np.__version__}. "
        f"Cleaned row count: **{len(train) + len(test):,}**.",
        "",
        "## Cleaning log",
        "",
        _markdown_table(
            ["Stage", "Rows", "Missing cells (distance_km, prep_time_min, rider_load, weather)"],
            [[row["step"], row["rows"], row["missing_cells"]] for row in cleaning_log]
            + [
                ["Outlier flagging — train (train-derived fences)", len(outlier_train),
                 int(outlier_train[MISSING_COLUMNS].isna().sum().sum())],
                ["Outlier flagging — test (same train-derived fences)", len(outlier_test),
                 int(outlier_test[MISSING_COLUMNS].isna().sum().sum())],
                ["Imputation — train", len(train_imputed), int(train_imputed.isna().sum().sum())],
                ["Imputation — test", len(test_imputed), int(test_imputed.isna().sum().sum())],
            ],
        ),
        "",
        f"The training IQR fences for `order_value_inr` are **{_fmt(lower)}** and "
        f"**{_fmt(upper)}**. They flag {int(outlier_train['is_value_outlier'].sum())} training "
        f"rows and {int(outlier_test['is_value_outlier'].sum())} test rows. Flags are retained "
        "as `is_value_outlier`; no rows are removed or capped at this stage.",
        "",
        "## Training/test split and joins",
        "",
        f"Training rows: {len(train):,}; test rows: {len(test):,}. The split is stratified on "
        "`cancelled` and is performed before any descriptive statistics or train-derived "
        "transformation. Restaurants and customers were left-joined to the imputed training "
        "orders using `_merge_restaurant` and `_merge_customer`; both indicators contain "
        "zero `left_only` rows. The customer `city` duplicate was dropped before joining.",
        "",
        "### Mean delivery time, order count, and cancellation rate by city and weather",
        "",
    ]

    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns=["city"])
    merged = train_imputed.merge(
        restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
    ).merge(customers, on="customer_id", how="left", indicator="_merge_customer")
    assert not merged["_merge_restaurant"].eq("left_only").any()
    assert not merged["_merge_customer"].eq("left_only").any()

    grouped = (
        merged.groupby(["city", "weather"], observed=True)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reindex(pd.MultiIndex.from_product([CITY_NAMES, WEATHER_NAMES], names=["city", "weather"]))
        .reset_index()
    )
    report.append(
        _markdown_table(
            ["City", "Weather", "Mean delivery (min)", "Orders", "Cancellation rate"],
            [
                [row.city, row.weather, _fmt(row.mean_delivery_time_min), int(row.order_count),
                 _fmt(row.cancellation_rate)]
                for row in grouped.itertuples(index=False)
            ],
        )
    )
    city_pct = (
        merged.assign(over_60=merged["delivery_time_min"] > 60)
        .groupby("city", observed=True)["over_60"]
        .mean()
        .reindex(CITY_NAMES)
        .mul(100)
    )
    report.extend(
        [
            "",
            "### Percentage of orders over 60 minutes by city",
            "",
            _markdown_table(
                ["City", "Orders over 60 min (%)"],
                [[city, _fmt(float(city_pct.loc[city]))] for city in CITY_NAMES],
            ),
            "",
            "## NumPy verification",
            "",
            "The following calculations use Boolean masks and NumPy axis reductions (no Python "
            "loop over rows). The pandas and NumPy values agree within 1e-6.",
            "",
        ]
    )

    y = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    city_values = train_imputed["city"].to_numpy()
    weather_values = train_imputed["weather"].to_numpy()
    city_mask = city_values[:, None] == np.asarray(CITY_NAMES)[None, :]
    over_60_pct_np = (city_mask & (y[:, None] > 60)).sum(axis=0) / city_mask.sum(axis=0) * 100
    cell_mask = (
        (city_values[:, None, None] == np.asarray(CITY_NAMES)[None, :, None])
        & (weather_values[:, None, None] == np.asarray(WEATHER_NAMES)[None, None, :])
    )
    sums = np.where(cell_mask, y[:, None, None], 0.0).sum(axis=0)
    counts = cell_mask.sum(axis=0)
    means_np = sums / counts
    pandas_means = grouped.pivot(
        index="city", columns="weather", values="mean_delivery_time_min"
    ).reindex(index=CITY_NAMES, columns=WEATHER_NAMES).to_numpy(dtype=float)
    pct_diff = float(np.max(np.abs(over_60_pct_np - city_pct.to_numpy(dtype=float))))
    mean_diff = float(np.max(np.abs(means_np - pandas_means)))
    assert pct_diff <= 1e-6, f"NumPy/pandas per-city percentage difference: {pct_diff}"
    assert mean_diff <= 1e-6, f"NumPy/pandas city-weather mean difference: {mean_diff}"
    report.append(f"Maximum absolute difference, per-city percentage: **{pct_diff:.3g}**.")
    report.append(f"Maximum absolute difference, 5×3 mean-time matrix: **{mean_diff:.3g}**.")
    report.extend(["", "## Exploratory analysis (training set only)", ""])

    exploratory_rows = []
    for column in ["delivery_time_min", "order_value_inr"]:
        values = train_imputed[column].astype(float)
        exploratory_rows.append(
            [column, _fmt(float(values.skew())), _fmt(float(np.log1p(values).skew()))]
        )
    report.extend(
        [
            "Skewness before and after `log1p` transformation:",
            "",
            _markdown_table(["Feature", "Raw skewness", "log1p skewness"], exploratory_rows),
            "",
        ]
    )
    numeric_features = [
        "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"
    ]
    correlations = train_imputed[numeric_features + ["delivery_time_min"]].corr()[
        "delivery_time_min"
    ].drop("delivery_time_min")
    correlations = correlations.reindex(correlations.abs().sort_values(ascending=False).index).head(3)
    report.extend(
        [
            "Three numeric input features with the largest absolute Pearson correlation to "
            "`delivery_time_min`:",
            "",
            _markdown_table(
                ["Feature", "Pearson correlation"],
                [[name, _fmt(float(value))] for name, value in correlations.items()],
            ),
            "",
            "Data-quality defects are counted on the deduplicated raw rows; counts can overlap "
            "across dimensions.",
            "",
            _markdown_table(
                ["Dimension", "Concrete defect", "Affected rows", "Cleaning step"],
                _quality_counts(raw),
            ),
            "",
            "## Hypothesis tests (imputed training set only)",
            "",
            "### 1. Clear versus rain delivery times",
            "",
        ]
    )

    clear_sample = train_imputed.loc[train_imputed["weather"].eq("clear"), "delivery_time_min"].sample(
        n=500, random_state=42
    ).to_numpy(dtype=float)
    rain_sample = train_imputed.loc[train_imputed["weather"].eq("rain"), "delivery_time_min"].sample(
        n=500, random_state=42
    ).to_numpy(dtype=float)
    clear_shapiro = stats.shapiro(clear_sample)
    rain_shapiro = stats.shapiro(rain_sample)
    normal = clear_shapiro.pvalue >= 0.05 and rain_shapiro.pvalue >= 0.05
    if normal:
        test_1 = stats.ttest_ind(clear_sample, rain_sample, equal_var=False)
        test_1_name = "Welch independent two-sample t-test"
    else:
        test_1 = stats.mannwhitneyu(clear_sample, rain_sample, alternative="two-sided")
        test_1_name = "Mann–Whitney U test"
    decision_1 = (
        "Reject H0: weather groups differ statistically in delivery time; operations should "
        "not assume the same delivery-time distribution for clear and rainy conditions."
        if test_1.pvalue < 0.05
        else "Fail to reject H0: this sample provides insufficient evidence that clear and rainy "
        "delivery times differ."
    )
    report.extend(
        [
            f"Shapiro–Wilk on independent random samples of 500: clear W={_fmt(clear_shapiro.statistic)}, "
            f"p={_fmt(clear_shapiro.pvalue)}; rain W={_fmt(rain_shapiro.statistic)}, "
            f"p={_fmt(rain_shapiro.pvalue)}. At α=0.05, "
            f"{'both samples look consistent with normality' if normal else 'at least one sample rejects normality'}, "
            f"so the selected comparison is **{test_1_name}**.",
            "",
            _markdown_table(
                ["H0", "H1", "Test statistic", "p-value", "α", "Decision"],
                [[
                    "Clear and rain delivery-time distributions have the same location.",
                    "Their locations differ.",
                    f"{_fmt(float(test_1.statistic))} ({test_1_name})",
                    _fmt(float(test_1.pvalue)),
                    "0.05",
                    decision_1,
                ]],
            ),
            "",
            "### 2. Delivery time across cities",
            "",
        ]
    )

    city_samples = [
        train_imputed.loc[train_imputed["city"].eq(city), "delivery_time_min"].to_numpy(dtype=float)
        for city in CITY_NAMES
    ]
    if normal:
        city_test = stats.f_oneway(*city_samples)
        city_test_name = "One-way ANOVA"
        city_h0 = "All five city mean delivery times are equal."
        city_h1 = "At least one city mean delivery time differs."
        city_effect = "city mean delivery times differ"
        city_no_effect = "there is insufficient evidence of different city mean delivery times"
    else:
        city_test = stats.kruskal(*city_samples)
        city_test_name = "Kruskal–Wallis test"
        city_h0 = "The five city delivery-time distributions have the same location."
        city_h1 = "At least one city distribution has a different location."
        city_effect = "delivery-time distributions differ by city"
        city_no_effect = "there is insufficient evidence that delivery-time distributions differ by city"
    city_decision = (
        f"Reject H0: {city_effect}; the platform should account for city-level delivery patterns."
        if city_test.pvalue < 0.05
        else f"Fail to reject H0: {city_no_effect}."
    )
    report.extend(
        [
            f"{city_test_name} was chosen using the normality result above.",
            "",
            _markdown_table(
                ["H0", "H1", "Test statistic", "p-value", "α", "Decision"],
                [[city_h0, city_h1, _fmt(float(city_test.statistic)), _fmt(float(city_test.pvalue)),
                  "0.05", city_decision]],
            ),
            "",
            "### 3. Payment mode and cancellation",
            "",
        ]
    )

    observed = pd.crosstab(train_imputed["payment_mode"], train_imputed["cancelled"]).reindex(
        index=["upi", "card", "cod", "wallet"], columns=[0, 1], fill_value=0
    )
    chi2, chi_p, dof, expected = stats.chi2_contingency(observed)
    expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    observed_rows = [[mode, int(observed.loc[mode, 0]), int(observed.loc[mode, 1])] for mode in observed.index]
    expected_rows = [[mode, _fmt(expected_df.loc[mode, 0]), _fmt(expected_df.loc[mode, 1])]
                     for mode in expected_df.index]
    chi_decision = (
        "Reject H0: payment mode and cancellation are associated in the training data."
        if chi_p < 0.05
        else "Fail to reject H0: no statistically significant association was detected."
    )
    report.extend(
        [
            "Observed frequencies:",
            "",
            _markdown_table(["Payment mode", "Completed (0)", "Cancelled (1)"], observed_rows),
            "",
            "Expected frequencies under independence:",
            "",
            _markdown_table(["Payment mode", "Completed (0)", "Cancelled (1)"], expected_rows),
            "",
            _markdown_table(
                ["H0", "H1", "Test statistic (df)", "p-value", "α", "Decision"],
                [[
                    "Payment mode and cancellation are independent.",
                    "Payment mode and cancellation are associated.",
                    f"{_fmt(float(chi2))} ({dof})",
                    _fmt(float(chi_p)),
                    "0.05",
                    chi_decision,
                ]],
            ),
            "",
            "A significant association does not establish that payment mode causes cancellation: "
            "customer, order, and operational factors may confound the relationship, and this "
            "observational test does not randomise payment mode.",
            "",
            "### 4. 95% confidence interval for mean delivery time",
            "",
        ]
    )

    mean_eta = float(train_imputed["delivery_time_min"].mean())
    std_eta = float(train_imputed["delivery_time_min"].std(ddof=1))
    n_eta = len(train_imputed)
    margin = 1.96 * std_eta / np.sqrt(n_eta)
    ci_low, ci_high = mean_eta - margin, mean_eta + margin
    report.extend(
        [
            f"Training mean = {_fmt(mean_eta)} minutes; sample standard deviation = "
            f"{_fmt(std_eta)}; n = {n_eta:,}; 95% interval = **[{_fmt(ci_low)}, "
            f"{_fmt(ci_high)}] minutes** using x̄ ± 1.96 × s/√n.",
            "",
            "A 95% confidence procedure would contain the true population mean in 95% of "
            "repeated samples constructed this way; it does not mean there is a 95% probability "
            "that this fixed interval contains the mean.",
            "",
            "For test 1, a Type I error is concluding that clear and rain delivery times differ "
            "when they do not; a Type II error is failing to detect a real difference.",
            "",
        ]
    )
    return "\n".join(report)


def main() -> None:
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    cleaned = clean_orders(raw)
    _cleaning_assertions(cleaned)
    print(f"Cleaned order rows: {len(cleaned)}")

    train, test = train_test_split(
        cleaned, test_size=0.20, random_state=42, stratify=cleaned["cancelled"]
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    train, test, lower, upper = flag_outliers(train, test)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    train_imputed, test_imputed = impute_train_test(train, test)
    train_imputed.to_csv("data/train_imputed.csv", index=False)
    test_imputed.to_csv("data/test_imputed.csv", index=False)

    report = _audit(
        raw,
        train,
        test,
        train,
        test,
        train_imputed,
        test_imputed,
        cleaned.attrs["cleaning_log"],
        lower,
        upper,
    )
    Path("reports").mkdir(exist_ok=True)
    Path("reports/partA_data_audit.md").write_text(report, encoding="utf-8")
    print(f"Train rows: {len(train)} | test rows: {len(test)}")
    print(f"Outlier flags: train={int(train['is_value_outlier'].sum())} | test={int(test['is_value_outlier'].sum())}")
    print(f"NumPy/pandas maximum absolute difference: {report.split('Maximum absolute difference, 5×3 mean-time matrix: **')[1].split('**')[0]}")


if __name__ == "__main__":
    main()
