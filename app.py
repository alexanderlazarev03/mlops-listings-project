import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from scipy.stats import ks_2samp


st.set_page_config(
    page_title="Airbnb Prediction Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("Airbnb Prediction Analytics")

st.caption(
    "Inference Analysis | HSE MLOps Course Project | 2026"
)

st.markdown(
    """
    Analyze model predictions, compare datasets,
    evaluate prediction distributions and model quality.
    No running API or Docker containers are required.
    """
)


def load_predictions(file):

    df = pd.read_csv(file)

    if "predicted_price" not in df.columns:
        raise ValueError(
            "CSV must contain a predicted_price column."
        )

    df["predicted_price"] = pd.to_numeric(
        df["predicted_price"],
        errors="coerce"
    )

    df["predicted_price"] = df[
        "predicted_price"
    ].replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=["predicted_price"]
    ).copy()

    if df.empty:
        raise ValueError("No valid predictions found.")

    if "actual_price" not in df.columns:
        if "price" in df.columns:
            df["actual_price"] = df["price"]

    if "actual_price" in df.columns:
        df["actual_price"] = pd.to_numeric(
            df["actual_price"],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    return df


def descriptive_statistics(df):

    values = df["predicted_price"]

    return pd.Series({
        "Observations": len(values),
        "Mean": values.mean(),
        "Median": values.median(),
        "Standard deviation": values.std(),
        "Minimum": values.min(),
        "25th percentile": values.quantile(0.25),
        "75th percentile": values.quantile(0.75),
        "95th percentile": values.quantile(0.95),
        "99th percentile": values.quantile(0.99),
        "Maximum": values.max()
    })


def quality_metrics(df):

    if "actual_price" not in df.columns:
        return None

    valid = df.dropna(
        subset=["actual_price", "predicted_price"]
    )

    if valid.empty:
        return None

    actual = valid["actual_price"].to_numpy()
    predicted = valid["predicted_price"].to_numpy()

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(np.mean(errors ** 2))

    denominator = np.sum(
        (actual - actual.mean()) ** 2
    )

    r2 = (
        1 - np.sum(errors ** 2) / denominator
        if denominator > 0 else np.nan
    )

    return pd.Series({
        "Evaluated observations": len(valid),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Mean prediction error": np.mean(
            predicted - actual
        )
    })


def calculate_psi(baseline, new):

    edges = np.unique(
        np.quantile(
            baseline,
            np.linspace(0, 1, 11)
        )
    )

    if len(edges) < 3:
        return None

    edges[0] = -np.inf
    edges[-1] = np.inf

    baseline_counts = np.histogram(
        baseline,
        bins=edges
    )[0]

    new_counts = np.histogram(
        new,
        bins=edges
    )[0]

    baseline_share = (
        baseline_counts + 0.5
    ) / (
        baseline_counts.sum()
        + 0.5 * len(baseline_counts)
    )

    new_share = (
        new_counts + 0.5
    ) / (
        new_counts.sum()
        + 0.5 * len(new_counts)
    )

    return float(
        np.sum(
            (new_share - baseline_share)
            * np.log(new_share / baseline_share)
        )
    )


st.sidebar.header("Analysis Settings")

analysis_mode = st.sidebar.radio(
    "Comparison type",
    [
        "Dataset comparison",
        "Model comparison"
    ]
)

st.sidebar.info(
    "Upload CSV files containing predicted_price. "
    "The actual_price column is optional."
)

left, right = st.columns(2)

with left:

    baseline_file = st.file_uploader(
        "Upload baseline predictions",
        type=["csv"],
        key="baseline"
    )

with right:

    new_file = st.file_uploader(
        "Upload new predictions",
        type=["csv"],
        key="new"
    )

if baseline_file is None:

    st.info("Upload a baseline CSV to start the analysis.")
    st.stop()

try:

    baseline_df = load_predictions(baseline_file)

    new_df = (
        load_predictions(new_file)
        if new_file is not None
        else None
    )

except Exception as error:

    st.error(str(error))
    st.stop()


st.divider()

st.header("Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Baseline observations",
    f"{len(baseline_df):,}"
)

c2.metric(
    "Baseline mean",
    f"{baseline_df['predicted_price'].mean():.2f}"
)

if new_df is not None:

    c3.metric(
        "New observations",
        f"{len(new_df):,}"
    )

    c4.metric(
        "New mean",
        f"{new_df['predicted_price'].mean():.2f}",
        delta=round(
            new_df["predicted_price"].mean()
            - baseline_df["predicted_price"].mean(),
            2
        )
    )


st.header("Descriptive Statistics")

statistics = descriptive_statistics(
    baseline_df
).to_frame("Baseline")

if new_df is not None:

    statistics["New"] = descriptive_statistics(new_df)

    statistics["Difference"] = (
        statistics["New"]
        - statistics["Baseline"]
    )

st.dataframe(
    statistics.round(4),
    use_container_width=True
)


baseline_plot = baseline_df[[
    "predicted_price"
]].copy()

baseline_plot["Dataset"] = "Baseline"

plot_parts = [baseline_plot]

if new_df is not None:

    new_plot = new_df[[
        "predicted_price"
    ]].copy()

    new_plot["Dataset"] = "New"

    plot_parts.append(new_plot)

plot_data = pd.concat(
    plot_parts,
    ignore_index=True
)


st.header("Prediction Distributions")

histogram = (
    alt.Chart(plot_data)
    .transform_bin(
        as_=["price_start", "price_end"],
        field="predicted_price",
        bin=alt.Bin(maxbins=50)
    )
    .transform_aggregate(
        count="count()",
        groupby=[
            "Dataset",
            "price_start",
            "price_end"
        ]
    )
    .transform_joinaggregate(
        total="sum(count)",
        groupby=["Dataset"]
    )
    .transform_calculate(
        share="datum.count / datum.total"
    )
    .mark_bar(opacity=0.5)
    .encode(
        x=alt.X(
            "price_start:Q",
            title="Predicted price"
        ),
        x2="price_end:Q",
        y=alt.Y(
            "share:Q",
            stack=None,
            title="Share of observations",
            axis=alt.Axis(format="%")
        ),
        color="Dataset:N"
    )
    .properties(height=350)
)

st.altair_chart(
    histogram,
    use_container_width=True
)


st.header("Boxplot Comparison")

boxplot = alt.Chart(plot_data).mark_boxplot(
    extent=1.5
).encode(
    x=alt.X(
        "Dataset:N",
        title="Dataset"
    ),
    y=alt.Y(
        "predicted_price:Q",
        title="Predicted price"
    ),
    color="Dataset:N"
).properties(
    height=350
)

st.altair_chart(
    boxplot,
    use_container_width=True
)


st.header("Empirical Cumulative Distribution")

ecdf_parts = []

for dataset, group in plot_data.groupby("Dataset"):

    values = np.sort(
        group["predicted_price"].to_numpy()
    )

    ecdf_parts.append(
        pd.DataFrame({
            "Predicted price": values,
            "Cumulative probability": (
                np.arange(1, len(values) + 1)
                / len(values)
            ),
            "Dataset": dataset
        })
    )

ecdf_data = pd.concat(
    ecdf_parts,
    ignore_index=True
)

ecdf_chart = alt.Chart(
    ecdf_data
).mark_line().encode(
    x="Predicted price:Q",
    y="Cumulative probability:Q",
    color="Dataset:N"
).properties(
    height=350
)

st.altair_chart(
    ecdf_chart,
    use_container_width=True
)


if new_df is not None:

    st.header("Distribution Comparison")

    baseline_values = baseline_df[
        "predicted_price"
    ].to_numpy()

    new_values = new_df[
        "predicted_price"
    ].to_numpy()

    psi = calculate_psi(
        baseline_values,
        new_values
    )

    ks_result = ks_2samp(
        baseline_values,
        new_values
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Population Stability Index",
        f"{psi:.4f}" if psi is not None else "N/A"
    )

    c2.metric(
        "KS statistic",
        f"{ks_result.statistic:.4f}"
    )

    if analysis_mode == "Model comparison":

        st.info(
            "Distribution differences may reflect "
            "changes in model predictions rather than "
            "changes in the underlying population."
        )

    else:

        st.caption(
            "PSI and KS summarize differences between "
            "prediction distributions. Distribution "
            "changes do not necessarily imply "
            "deterioration in model quality."
        )


st.header("Model Quality")

baseline_quality = quality_metrics(baseline_df)

new_quality = (
    quality_metrics(new_df)
    if new_df is not None
    else None
)

quality_parts = []

if baseline_quality is not None:

    quality_parts.append(
        baseline_quality.rename("Baseline")
    )

if new_quality is not None:

    quality_parts.append(
        new_quality.rename("New")
    )

if quality_parts:

    quality_table = pd.concat(
        quality_parts,
        axis=1
    )

    st.dataframe(
        quality_table.round(4),
        use_container_width=True
    )

    if (
        baseline_quality is not None
        and new_quality is not None
        and baseline_quality["MAE"] > 0
    ):

        mae_change = (
            new_quality["MAE"]
            / baseline_quality["MAE"] - 1
        ) * 100

        st.metric(
            "Relative MAE change",
            f"{mae_change:.2f}%",
            delta=f"{mae_change:.2f}%",
            delta_color="inverse"
        )

else:

    st.info(
        "Actual prices are unavailable. "
        "Only prediction distributions are analyzed."
    )


st.header("Data Preview")

with st.expander("Baseline dataset"):

    st.dataframe(
        baseline_df.head(100),
        use_container_width=True
    )

if new_df is not None:

    with st.expander("New dataset"):

        st.dataframe(
            new_df.head(100),
            use_container_width=True
        )


st.download_button(
    "Download descriptive statistics",
    data=statistics.to_csv().encode("utf-8"),
    file_name="prediction_statistics.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "Airbnb Price Prediction | HSE MLOps | 2026"
)
