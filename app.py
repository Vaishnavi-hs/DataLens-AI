"""DataLens AI - a beginner-friendly dataset understanding assistant."""

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.ai_assistant import api_key_available, ask_dataset_question, generate_ai_insights
from utils.data_profiler import build_dataset_context, get_column_profile, get_local_insights, get_numeric_statistics, get_suggested_questions, read_csv_safely
from utils.visualizations import categorical_chart, correlation_chart, missing_values_chart, numeric_chart

st.set_page_config(page_title="DataLens AI", page_icon="\U0001F4CA", layout="wide")


def apply_style() -> None:
    st.markdown("""<style>
        .stApp { background: #f7f8fc; }
        .hero { background: linear-gradient(115deg, #182a73, #4f46e5); padding: 2.2rem; border-radius: 18px; color: white; margin-bottom: 1.4rem; }
        .hero h1 { margin: 0; font-size: 2.5rem; } .hero p { margin: .45rem 0 0; font-size: 1.05rem; opacity: .9; }
        div[data-testid="stMetric"] { background: white; border: 1px solid #e5e7eb; padding: 1rem; border-radius: 14px; }
        .stTabs [data-baseweb="tab-list"] { gap: .6rem; } .stTabs [data-baseweb="tab"] { background: #eef2ff; border-radius: 9px 9px 0 0; }
        </style>""", unsafe_allow_html=True)


def load_sample_data() -> pd.DataFrame | None:
    try:
        return pd.read_csv(Path(__file__).with_name("sample_data.csv"))
    except (OSError, pd.errors.ParserError):
        return None


apply_style()
st.markdown("""<div class="hero"><h1>\U0001F4CA DataLens AI</h1><p>Upload a CSV and turn raw data into clear, student-friendly understanding.</p></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Get started")
    uploaded_file = st.file_uploader("Upload a CSV dataset", type=["csv"], help="CSV files only.")
    if st.button("Try the included sample data", use_container_width=True):
        sample_df = load_sample_data()
        if sample_df is not None:
            st.session_state["dataset"] = sample_df
            st.session_state["dataset_name"] = "sample_data.csv"
            st.session_state.pop("load_error", None)
        else:
            st.session_state["load_error"] = "The included sample file could not be read."
    st.divider()
    st.caption("Your file is analysed in this app. AI requests receive a compact summary, not the whole CSV.")

if uploaded_file is not None:
    file_marker = f"{uploaded_file.name}-{uploaded_file.size}"
    if st.session_state.get("file_marker") != file_marker:
        df, error = read_csv_safely(uploaded_file.getvalue())
        st.session_state["file_marker"] = file_marker
        if error:
            st.session_state.pop("dataset", None)
            st.session_state["load_error"] = error
        else:
            st.session_state["dataset"] = df
            st.session_state["dataset_name"] = uploaded_file.name
            st.session_state.pop("load_error", None)

if st.session_state.get("load_error"):
    st.error(st.session_state["load_error"])
df = st.session_state.get("dataset")
if df is None:
    st.info("Upload a CSV from the sidebar, or load the included sample data to explore DataLens AI.")
    st.stop()

profile = get_column_profile(df)
numeric_stats = get_numeric_statistics(df)
context = build_dataset_context(df, profile, numeric_stats)
st.success(f"Ready to explore **{st.session_state.get('dataset_name', 'your dataset')}**.")
overview_tab, explore_tab, insights_tab, questions_tab, ask_tab = st.tabs(["Overview", "Explore", "AI Insights", "Suggested Questions", "Ask DataLens AI"])

with overview_tab:
    st.header("Dataset overview")
    st.caption("A quick health check for your uploaded dataset.")
    metrics = st.columns(3)
    metrics[0].metric("Rows", f"{len(df):,}")
    metrics[1].metric("Columns", f"{len(df.columns):,}")
    metrics[2].metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    st.subheader("Dataset preview")
    max_rows = min(100, len(df))
    preview_rows = st.slider("Rows to preview", 1, max_rows, min(10, max_rows))
    st.dataframe(df.head(preview_rows), use_container_width=True)
    st.subheader("Column information")
    st.dataframe(profile, use_container_width=True, hide_index=True)
    if not numeric_stats.empty:
        st.subheader("Numerical statistics")
        st.dataframe(numeric_stats, use_container_width=True, hide_index=True)

with explore_tab:
    st.header("Explore your data")
    st.caption("Choose a column to see an appropriate visual summary.")
    selected_column = st.selectbox("Select a column", list(df.columns), key="explore_column")
    if pd.api.types.is_numeric_dtype(df[selected_column]):
        st.plotly_chart(numeric_chart(df, selected_column), use_container_width=True)
    else:
        st.plotly_chart(categorical_chart(df, selected_column), use_container_width=True)
    st.subheader("Data quality")
    if df.isna().sum().sum() == 0:
        st.success("Great - no missing values were found.")
    else:
        st.plotly_chart(missing_values_chart(df), use_container_width=True)
    if len(df.select_dtypes(include="number").columns) >= 2:
        st.subheader("Numeric relationships")
        st.plotly_chart(correlation_chart(df), use_container_width=True)

with insights_tab:
    st.header("AI Insights")
    st.caption("Simple explanations based on your dataset's structure and summary statistics.")
    if not api_key_available():
        st.info("Live OpenAI insights are not configured. Add `OPENAI_API_KEY` to enable them; local dataset insights remain available below.")
        st.subheader("Local dataset insights")
        st.caption("Generated by DataLens AI's built-in dataset analysis, not by OpenAI.")
        st.markdown(get_local_insights(df, profile))
    else:
        if st.button("Generate AI insights", type="primary"):
            with st.spinner("DataLens AI is reading the dataset summary..."):
                answer, error = generate_ai_insights(context)
            if error:
                st.session_state["ai_insights_error"] = error
                st.session_state.pop("ai_insights", None)
            else:
                st.session_state["ai_insights"] = answer
                st.session_state.pop("ai_insights_error", None)
        if st.session_state.get("ai_insights_error"):
            st.warning(st.session_state["ai_insights_error"])
        if st.session_state.get("ai_insights"):
            st.subheader("Live OpenAI insights")
            st.markdown(st.session_state["ai_insights"])
        else:
            st.subheader("Local dataset insights")
            st.caption("Generated by DataLens AI's built-in dataset analysis, not by OpenAI.")
            st.markdown(get_local_insights(df, profile))

with questions_tab:
    st.header("Suggested investigation questions")
    st.caption("Use these as starting points for a school project, report, or deeper analysis.")
    for question in get_suggested_questions(df, profile):
        st.markdown(f"- {question}")

with ask_tab:
    st.header("Ask DataLens AI")
    st.caption("Ask about columns, missing values, distributions, patterns, or what to investigate next.")
    if not api_key_available():
        st.warning("Live OpenAI question answering is unavailable until OPENAI_API_KEY is configured. Explore the Overview, Explore, and Suggested Questions tabs in the meantime.")
    else:
        question = st.text_area("Your question", placeholder="For example: Which columns should I clean before analysis?")
        if st.button("Ask DataLens AI", type="primary"):
            if not question.strip():
                st.warning("Please enter a question first.")
            else:
                with st.spinner("Thinking about your dataset..."):
                    answer, error = ask_dataset_question(question, context)
                if error:
                    st.warning(error)
                else:
                    st.markdown("#### Live OpenAI answer")
                    st.markdown(answer)
