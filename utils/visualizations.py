"""Small Plotly charts for DataLens AI."""

import pandas as pd
import plotly.express as px

COLORS = ["#4f46e5", "#06b6d4", "#f59e0b", "#ec4899", "#10b981"]


def numeric_chart(df: pd.DataFrame, column: str):
    figure = px.histogram(df, x=column, nbins=30, title=f"Distribution of {column}", color_discrete_sequence=COLORS)
    figure.update_layout(template="plotly_white", bargap=0.08)
    return figure


def categorical_chart(df: pd.DataFrame, column: str):
    counts = df[column].fillna("Missing").astype(str).value_counts().head(15).reset_index()
    counts.columns = [column, "Count"]
    figure = px.bar(counts, x=column, y="Count", title=f"Top values in {column}", color_discrete_sequence=COLORS)
    figure.update_layout(template="plotly_white", xaxis_tickangle=-35)
    return figure


def missing_values_chart(df: pd.DataFrame):
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False).reset_index()
    missing.columns = ["Column", "Missing values"]
    figure = px.bar(missing, x="Column", y="Missing values", title="Missing values by column", color_discrete_sequence=["#ec4899"])
    figure.update_layout(template="plotly_white")
    return figure


def correlation_chart(df: pd.DataFrame):
    correlation = df.select_dtypes(include="number").corr(numeric_only=True)
    figure = px.imshow(correlation, text_auto=".2f", color_continuous_scale="Blues", title="Correlation between numeric columns", zmin=-1, zmax=1)
    figure.update_layout(template="plotly_white")
    return figure
