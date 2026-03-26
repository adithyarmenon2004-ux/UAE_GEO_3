import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

st.set_page_config(page_title="UAE Consumer Intelligence Dashboard", layout="wide")

model = pickle.load(open("model.pkl", "rb"))
df = pd.read_csv("clean_dataset.csv")
template = pd.read_csv("prediction_template.csv")

st.title("📊 UAE Consumer Intelligence Dashboard")
st.markdown("### Predict Purchase Behavior & Analyze Customer Segments")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Customers", len(df))
with col2:
    conversion_rate = (df["Will_Buy"] == "Yes").mean() * 100
    st.metric("Conversion Rate", f"{conversion_rate:.1f}%")
with col3:
    avg_spend = df["Max_Spend"].mean()
    st.metric("Avg Max Spend", f"AED {avg_spend:.0f}")

st.sidebar.header("🎯 Customer Input")

input_data = {}
for col in template.columns:
    if template[col].dtype == 'object':
        input_data[col] = st.sidebar.selectbox(col, template[col].unique())
    else:
        input_data[col] = st.sidebar.number_input(col, value=float(template[col].mean()))

new_df = pd.DataFrame([input_data])
new_df = new_df.reindex(columns=model.feature_names_in_, fill_value=0)

prediction = model.predict(new_df)[0]
proba = model.predict_proba(new_df)[0]

col1, col2 = st.columns([1, 2])
with col1:
    st.subheader("🎯 Prediction Result")
    if prediction == "Yes":
        st.success("High Purchase Intent ✅")
    else:
        st.error("Low Purchase Intent ❌")
    st.progress(float(max(proba)))
    st.write(f"Yes: {proba[1]:.2f}")
    st.write(f"No: {proba[0]:.2f}")

with col2:
    st.subheader("📋 Customer Profile")
    st.dataframe(new_df, use_container_width=True)

st.subheader("📊 Consumer Insights")
col1, col2 = st.columns(2)

with col1:
    purchase_counts = df["Will_Buy"].value_counts()
    fig, ax = plt.subplots()
    ax.bar(purchase_counts.index, purchase_counts.values)
    st.pyplot(fig)

with col2:
    age_purchase = pd.crosstab(df["Age"], df["Will_Buy"])
    fig, ax = plt.subplots()
    age_purchase.plot(kind="bar", ax=ax)
    st.pyplot(fig)

st.subheader("👤 Persona Insights")
persona_counts = df["Persona"].value_counts().head(5)
fig, ax = plt.subplots()
ax.barh(persona_counts.index, persona_counts.values)
st.pyplot(fig)
