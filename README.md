# DataLens AI

DataLens AI is a Streamlit Dataset Understanding Assistant built for a student project. Upload a CSV to get a quick overview, column profiles, statistics, visualizations, suggested questions, and optional OpenAI-powered explanations.

## Features

- Safe CSV upload with friendly validation messages
- Dataset preview, row/column/missing-value metrics
- Per-column data types, missing percentages, and unique counts
- Mean, median, minimum, maximum, and standard deviation for numeric columns
- Distribution, category, missing-data, and correlation charts
- Student-friendly local insights and investigation questions
- Optional OpenAI-powered insights and natural-language Q&A

## Run locally

1. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

2. Start the app:

   ```powershell
   streamlit run app.py
   ```

3. Open the local URL Streamlit shows in your browser.

## Enable AI features (optional)

The rest of the app works without an API key. For AI Insights and Ask DataLens AI, create an OpenAI API key and set it in your terminal before starting Streamlit:

```powershell
$env:OPENAI_API_KEY="your_key_here"
streamlit run app.py
```

Never put a real key in source code or commit it. DataLens AI only sends a compact dataset profile and summary statistics to the model—not every CSV row. You may optionally set `OPENAI_MODEL` to a model available to your account.

## Included sample

Use **Try the included sample data** in the sidebar, or upload `sample_data.csv`.
