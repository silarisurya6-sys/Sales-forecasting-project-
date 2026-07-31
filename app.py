import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Page Config
st.set_page_config(
    page_title="Sales Forecasting AI",
    page_icon="📊",
    layout="wide"
)

# Custom CSS (Futuristic UI)
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
    color:white;
}

h1 {
    text-align:center;
    font-size:50px;
}

.card {
    background: rgba(255,255,255,0.08);
    padding:25px;
    border-radius:15px;
    backdrop-filter: blur(10px);
    box-shadow:0 0 20px rgba(0,0,0,0.3);
}

</style>
""", unsafe_allow_html=True)

# Title
st.title("🚀 AI Sales Forecasting Dashboard")

st.write("Upload your business sales data and predict future demand using Machine Learning.")

# File uploader
uploaded_file = st.file_uploader("📂 Upload Sales CSV File", type=["csv"])

if uploaded_file:

    data = pd.read_csv(uploaded_file)

    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date")

    data["Time_Index"] = np.arange(len(data))

    X = data[["Time_Index"]]
    y = data["Sales"]

    model = LinearRegression()
    model.fit(X, y)

    data["Predicted_Sales"] = model.predict(X)

    st.subheader("📊 Sales Data")
    st.dataframe(data)

    # Slider
    future_months = st.slider("Select Months to Forecast", 1, 12, 3)

    future_index = np.arange(len(data), len(data)+future_months).reshape(-1,1)

    future_predictions = model.predict(future_index)

    last_date = data["Date"].max()

    future_dates = pd.date_range(last_date, periods=future_months+1, freq="M")[1:]

    future_df = pd.DataFrame({
        "Date": future_dates,
        "Forecasted Sales": future_predictions
    })

    st.subheader("🔮 Future Sales Forecast")
    st.dataframe(future_df)

    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Sales", int(data["Sales"].sum()))
    col2.metric("Average Sales", int(data["Sales"].mean()))
    col3.metric("Max Sales", int(data["Sales"].max()))

    # Plot
    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(data["Date"], data["Sales"], label="Actual Sales")
    ax.plot(data["Date"], data["Predicted_Sales"], linestyle="--", label="Predicted Sales")
    ax.plot(future_dates, future_predictions, linestyle="--", label="Future Forecast")

    ax.set_title("Sales Forecast Visualization")
    ax.legend()

    st.pyplot(fig)

else:
    st.info("Upload a CSV file to start forecasting.")