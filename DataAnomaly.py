import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Data Trust Tool", layout="wide")

st.title("📊 Data Trust Layer - Prototype")
st.write("Upload your dataset and instantly detect data issues.")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📁 Data Preview")
    st.dataframe(df.head())

    st.subheader("🔍 Running Data Quality Checks...")

    issues = []
    detailed_issues = {}

    # 1. Null Check (with row indices)
    null_counts = df.isnull().sum()
    for col, val in null_counts.items():
        if val > 0:
            rows = df[df[col].isnull()].index.tolist()
            issues.append(f"Column '{col}' has {val} missing values")
            detailed_issues[f"Nulls in {col}"] = rows

    # 2. Duplicate Rows (with indices)
    duplicate_mask = df.duplicated()
    duplicates = duplicate_mask.sum()
    if duplicates > 0:
        rows = df[duplicate_mask].index.tolist()
        issues.append(f"Dataset has {duplicates} duplicate rows")
        detailed_issues["Duplicate Rows"] = rows

    # 3. Anomaly Detection (Z-score based)
    numeric_cols = df.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        if df[col].std() == 0:
            continue
        z_scores = (df[col] - df[col].mean()) / df[col].std()
        anomaly_rows = df[np.abs(z_scores) > 3].index.tolist()
        if len(anomaly_rows) > 0:
            issues.append(f"Column '{col}' has {len(anomaly_rows)} anomalous values")
            detailed_issues[f"Anomalies in {col}"] = anomaly_rows

    # 4. Trust Score
    total_checks = len(df.columns) + 2
    issue_count = len(issues)
    trust_score = max(0, int(100 - (issue_count / total_checks) * 100))

    st.subheader("📊 Trust Score")
    st.metric(label="Data Trust Score", value=f"{trust_score}/100")

    # 5. Show Issues
    st.subheader("🚨 Issues Detected")
    if issues:
        for issue in issues:
            st.error(issue)
    else:
        st.success("No major issues found. Your data looks good!")

    # 6. Detailed Row-Level Issues + Show Data
    st.subheader("📍 Row-Level Issue Details")
    if detailed_issues:
        for key, rows in detailed_issues.items():
            with st.expander(f"{key} (Total rows: {len(rows)})"):
                st.write("Row indices:")
                st.write(rows[:100])

                if len(rows) > 100:
                    st.info("Showing first 100 rows only")

                # Show actual problematic rows
                if st.button(f"Show problematic rows for {key}"):
                    st.dataframe(df.loc[rows].head(100))
    else:
        st.info("No row-level issues found")

    # 7. AI Explanation
    st.subheader("🧠 AI Explanation")
    if issues:
        explanation = "Your dataset has data quality issues which may impact business decisions. Investigate the highlighted rows."
        st.warning(explanation)
    else:
        st.success("Your dataset is reliable for analysis.")

    # 8. Download Report (with details)
    report_data = []
    for key, rows in detailed_issues.items():
        report_data.append({"Issue": key, "Affected Rows": rows})

    report_df = pd.DataFrame(report_data)
    st.download_button("📥 Download Detailed Report", report_df.to_csv(index=False), "detailed_report.csv")

else:
    st.info("Please upload a CSV file to begin.")
