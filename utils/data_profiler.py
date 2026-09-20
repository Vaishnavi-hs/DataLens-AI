"""CSV validation and simple pandas-based dataset profiling."""

import csv
import io
from typing import Any

import pandas as pd


def read_csv_safely(file_bytes: bytes) -> tuple[pd.DataFrame | None, str | None]:
    if not file_bytes or not file_bytes.strip():
        return None, "This CSV is empty. Please upload a file with a header and at least one row."
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = file_bytes.decode("latin-1")
        except UnicodeDecodeError:
            return None, "This file uses an unsupported text encoding. Save it as a UTF-8 CSV and try again."
    if "\x00" in text:
        return None, "This does not look like a text CSV file. Please upload a valid CSV."
    try:
        header = next(csv.reader(io.StringIO(text)))
    except (csv.Error, StopIteration):
        return None, "This file does not appear to contain a valid CSV header."
    if not header or not any(name.strip() for name in header):
        return None, "This CSV needs at least one named column."
    duplicates = sorted({name for name in header if header.count(name) > 1 and name})
    if duplicates:
        return None, f"Duplicate column names were found: {', '.join(duplicates)}. Rename them and upload again."
    try:
        df = pd.read_csv(io.StringIO(text), on_bad_lines="error")
    except pd.errors.EmptyDataError:
        return None, "This CSV is empty. Please upload a file with a header and at least one row."
    except (pd.errors.ParserError, UnicodeError, ValueError) as error:
        return None, f"We could not read this CSV. Check its separators and formatting. ({error})"
    if df.empty:
        return None, "Your CSV has column headers but no data rows. Add data and try again."
    if len(df.columns) == 0:
        return None, "No columns were found in this CSV."
    return df, None


def get_column_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in df.columns:
        missing = int(df[column].isna().sum())
        rows.append({"Column": str(column), "Data type": str(df[column].dtype), "Missing values": missing, "Missing %": round((missing / len(df)) * 100, 1), "Unique values": int(df[column].nunique(dropna=True))})
    return pd.DataFrame(rows)


def get_numeric_statistics(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return pd.DataFrame()
    summary = numeric.agg(["mean", "median", "min", "max", "std"]).T.reset_index()
    return summary.rename(columns={"index": "Column", "std": "Standard deviation"}).round(2)


def get_local_insights(df: pd.DataFrame, profile: pd.DataFrame) -> str:
    numeric_columns = list(df.select_dtypes(include="number").columns)
    missing = int(df.isna().sum().sum())
    lines = [f"**Dataset snapshot:** This dataset has **{len(df):,} rows** and **{len(df.columns)} columns**.", f"It contains **{len(numeric_columns)} numerical** and **{len(df.columns) - len(numeric_columns)} non-numerical** column(s)."]
    if missing:
        highest = profile.sort_values("Missing values", ascending=False).iloc[0]
        lines.append(f"**Data quality:** There are **{missing:,} missing values**. Start by checking **{highest['Column']}**, which has the most missing values.")
    else:
        lines.append("**Data quality:** No missing values were detected, so the dataset is ready for initial exploration.")
    if numeric_columns:
        lines.append(f"**Next step:** Compare and visualize **{numeric_columns[0]}** to look for patterns or unusual values.")
    return "\n\n".join(lines)


def get_suggested_questions(df: pd.DataFrame, profile: pd.DataFrame) -> list[str]:
    questions: list[str] = []
    numeric = list(df.select_dtypes(include="number").columns)
    categorical = [column for column in df.select_dtypes(exclude="number").columns if not is_identifier_column(df, column)]
    missing_columns = profile.loc[profile["Missing values"] > 0, "Column"].tolist()
    if numeric:
        questions.append(f"What is the typical value and range of {numeric[0]}?")
    if len(numeric) >= 2:
        questions.append(f"Is there a relationship between {numeric[0]} and {numeric[1]}?")
    if categorical:
        questions.append(f"Which {categorical[0]} category appears most often?")
    if missing_columns:
        questions.append(f"How should I handle missing values in {missing_columns[0]}?")
    questions.append("Are there any unusual values or patterns worth investigating further?")
    return questions


def is_identifier_column(df: pd.DataFrame, column: str) -> bool:
    """Identify labels such as Name or Student_ID that are poor category questions."""
    normalized_name = str(column).strip().lower().replace(" ", "_")
    identifier_words = ("id", "identifier", "name", "email", "phone", "address", "roll_number")
    if normalized_name in identifier_words or normalized_name.endswith("_id"):
        return True
    non_missing = df[column].dropna()
    if len(non_missing) < 5:
        return False
    uniqueness_ratio = non_missing.nunique() / len(non_missing)
    return uniqueness_ratio >= 0.9


def build_dataset_context(df: pd.DataFrame, profile: pd.DataFrame, numeric_stats: pd.DataFrame) -> str:
    context = ["DATASET SUMMARY", f"Rows: {len(df)}; Columns: {len(df.columns)}; Total missing values: {int(df.isna().sum().sum())}", "COLUMN PROFILE:", profile.to_csv(index=False)]
    if not numeric_stats.empty:
        context.extend(["NUMERIC STATISTICS:", numeric_stats.to_csv(index=False)])
    return "\n".join(context)
