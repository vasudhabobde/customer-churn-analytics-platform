import streamlit as st
import pandas as pd

st.set_page_config(page_title="Churn Analytics Platform", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.02em; }

.stApp { background-color: #0E1729; color: #E7ECF3; }

/* KPI metric cards */
div[data-testid="stMetric"] {
    background-color: #141F35;
    border-left: 3px solid #2DD4BF;
    border-radius: 6px;
    padding: 16px 18px;
}
div[data-testid="stMetricLabel"] { color: #8B95A8; }
div[data-testid="stMetricValue"] { color: #E7ECF3; font-family: 'Space Grotesk', sans-serif; }

/* Section headers get a thin rule under them */
h2 { border-bottom: 1px solid #223052; padding-bottom: 8px; margin-top: 32px; }

/* Alert boxes */
div[data-testid="stAlert"] { border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

st.title("Customer Intelligence & Churn Analytics Platform")
st.write("Predicting customer churn and providing retention insights.")

# Load data
df = pd.read_csv("data/processed/telco_churn_features.csv")

# Calculate KPIs
churn_rate = df['Churn Value'].mean() * 100
high_risk_customers = df['Churn Value'].sum()
revenue_at_risk = df[df['Churn Value'] == 1]['Monthly Charges'].sum()

# Display KPIs
col1, col2, col3 = st.columns(3)
col1.metric("Churn Rate", f"{churn_rate:.1f}%")
col2.metric("High Risk Customers", f"{high_risk_customers:,}")
col3.metric("Monthly Revenue at Risk", f"${revenue_at_risk:,.0f}")
st.header("Exploratory Data Analysis")

import matplotlib.pyplot as plt
import seaborn as sns

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    sns.countplot(data=df, x='Churn Value', ax=ax)
    ax.set_title("Churn Distribution")
    st.pyplot(fig)

with col2:
    fig2, ax2 = plt.subplots()
    sns.boxplot(data=df, x='Churn Value', y='Tenure Months', ax=ax2)
    ax2.set_title("Tenure by Churn Status")
    st.pyplot(fig2)
    import joblib
import shap

st.header("Customer Churn Prediction")

# Load saved model and scaler
model = joblib.load("src/churn_model.pkl")
scaler = joblib.load("src/scaler.pkl")

# Let user pick a customer by row number
sample_customers = df.sample(100, random_state=42).index.tolist()
customer_id = st.selectbox("Select a customer (row number)", sample_customers)
# Get that customer's features (excluding the target column)
customer_data = df.drop('Churn Value', axis=1).loc[[customer_id]]

# Predict
churn_prob = model.predict_proba(customer_data)[0][1]

st.metric("Predicted Churn Probability", f"{churn_prob*100:.1f}%")

if churn_prob > 0.5:
    st.error("⚠️ High Risk: This customer is likely to churn")
else:
    st.success("✅ Low Risk: This customer is likely to stay")

# SHAP explanation for this customer
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(customer_data)

st.subheader("Why this prediction?")
fig3 = plt.figure(figsize=(10, 3))
shap.force_plot(explainer.expected_value[1], shap_values[0, :, 1], 
                 customer_data.iloc[0], matplotlib=True, show=False)
st.pyplot(plt.gcf())
plt.clf()
st.header("What-If Analysis")
st.write("Adjust this customer's attributes to see how their churn risk changes.")

# Start with the same customer's data
whatif_data = customer_data.copy()

col1, col2 = st.columns(2)

with col1:
    new_tenure = st.slider("Tenure (Months)", 0, 72, int(whatif_data['Tenure Months'].values[0]))
    whatif_data['Tenure Months'] = new_tenure

    new_contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    whatif_data['Contract_One year'] = 1 if new_contract == "One year" else 0
    whatif_data['Contract_Two year'] = 1 if new_contract == "Two year" else 0

with col2:
    new_monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, float(whatif_data['Monthly Charges'].values[0]))
    whatif_data['Monthly Charges'] = new_monthly

# Recalculate prediction with new values
new_prob = model.predict_proba(whatif_data)[0][1]

st.metric("Updated Churn Probability", f"{new_prob*100:.1f}%", 
          delta=f"{(new_prob - churn_prob)*100:.1f}%")
st.header("Customer Risk Segmentation")
st.write("Customers grouped by churn risk severity.")

# Predict churn probability for ALL customers at once
all_features = df.drop('Churn Value', axis=1)
df['Risk Score'] = model.predict_proba(all_features)[:, 1]

# Define risk bands
def risk_band(score):
    if score >= 0.90:
        return "Critical (90%+)"
    elif score >= 0.70:
        return "High (70-89%)"
    elif score >= 0.50:
        return "Medium (50-69%)"
    else:
        return "Low (<50%)"

df['Risk Band'] = df['Risk Score'].apply(risk_band)

# Show counts per band
band_counts = df['Risk Band'].value_counts().reindex(
    ["Critical (90%+)", "High (70-89%)", "Medium (50-69%)", "Low (<50%)"]
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Critical (90%+)", int(band_counts["Critical (90%+)"]))
col2.metric("High (70-89%)", int(band_counts["High (70-89%)"]))
col3.metric("Medium (50-69%)", int(band_counts["Medium (50-69%)"]))
col4.metric("Low (<50%)", int(band_counts["Low (<50%)"]))

# Let user pick a band to view details
selected_band = st.selectbox("View customers in band:", 
                               ["Critical (90%+)", "High (70-89%)", "Medium (50-69%)", "Low (<50%)"])

band_customers = df[df['Risk Band'] == selected_band].sort_values('Risk Score', ascending=False)

display_cols = ['Risk Score', 'Tenure Months', 'Monthly Charges', 'Contract_Two year', 'Internet Service_Fiber optic']
band_display = band_customers[display_cols].head(50).copy()
band_display['Risk Score'] = (band_display['Risk Score'] * 100).round(1).astype(str) + '%'
st.dataframe(band_display, use_container_width=True)
st.subheader("Recommended Retention Actions")

recommendations = []

if customer_data['Contract_Two year'].values[0] == 0 and customer_data['Contract_One year'].values[0] == 0:
    recommendations.append("📄 Offer a discount to upgrade from month-to-month to a 1-year or 2-year contract.")

if customer_data['Internet Service_Fiber optic'].values[0] == 1:
    recommendations.append("📶 Review pricing/service quality for fiber optic — this segment shows elevated churn.")

if customer_data['Tenure Months'].values[0] < 12:
    recommendations.append("👋 Prioritize onboarding outreach — this customer is in their first year, the highest-risk period.")

if customer_data['Monthly Charges'].values[0] > 80:
    recommendations.append("💰 Consider a loyalty discount — this customer has high monthly charges.")

if customer_data['Tech Support_Yes'].values[0] == 0:
    recommendations.append("🛠️ Offer a free trial of Tech Support — customers without it churn more often.")

if churn_prob < 0.5:
    st.info("✅ This customer is currently low-risk. No urgent action needed — continue standard engagement.")
elif len(recommendations) == 0:
    st.warning("⚠️ High risk detected, but no specific rule matched. Recommend manual review.")
else:
    for rec in recommendations:
        st.write(rec)
st.header("Download Report")
st.write("Export the at-risk customer list for offline use.")

# Prepare a clean, readable export
export_df = df[df['Churn Value'] == 0].copy()  # customers who haven't churned yet (still actionable)
export_df = export_df.sort_values('Risk Score', ascending=False)
export_df['Risk Score'] = (export_df['Risk Score'] * 100).round(1)

export_columns = ['Risk Score', 'Risk Band', 'Tenure Months', 'Monthly Charges', 'CLTV']
export_data = export_df[export_columns].head(100)

csv = export_data.to_csv(index=False)

st.download_button(
    label="📥 Download Top 100 At-Risk Customers (CSV)",
    data=csv,
    file_name="at_risk_customers_report.csv",
    mime="text/csv"
)
# Download Report
st.header("Download Report")
st.write("Export the at-risk customer list for offline use.")

export_df = df[df['Churn Value'] == 0].copy()
export_df = export_df.sort_values('Risk Score', ascending=False)
export_df['Risk Score'] = (export_df['Risk Score'] * 100).round(1)

export_columns = ['Risk Score', 'Risk Band', 'Tenure Months', 'Monthly Charges', 'CLTV']
export_data = export_df[export_columns].head(100)

csv = export_data.to_csv(index=False)

st.download_button(
    label="📥 Download Top 100 At-Risk Customers (CSV)",
    data=csv,
    file_name="at_risk_customers_report.csv",
    mime="text/csv"
)
