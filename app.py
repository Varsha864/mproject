import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Sales Forecasting", layout="wide")

# Navigation using session state
if 'page' not in st.session_state:
    st.session_state.page = 'home'

def go_to_results():
    st.session_state.page = 'results'

# HOME PAGE
if st.session_state.page == 'home':
    st.title("🏠 Welcome to Sales Forecasting App")
    st.markdown("Upload your **e-commerce CSV file** to get started.")

    uploaded_file = st.file_uploader("📁 Upload CSV", type="csv")

    if uploaded_file:
        try:
            data = pd.read_csv(uploaded_file)
            st.session_state.data = data  # Save data in session state

            st.success("✅ File uploaded successfully!")
            if st.button("🔍 Analyze Data"):
                go_to_results()
        except Exception as e:
            st.error(f"❌ Error reading file: {e}")

# RESULTS PAGE
elif st.session_state.page == 'results':
    st.title("📊 Sales Forecasting Dashboard")
    
    if 'data' not in st.session_state:
        st.warning("⚠️ No data uploaded yet. Please go back to the home page.")
        if st.button("🔙 Back to Home"):
            st.session_state.page = 'home'
        st.stop()

    data = st.session_state.data

    # Preprocessing
    data['order_date'] = pd.to_datetime(data['order_date'], dayfirst=True, errors='coerce')
    data.dropna(subset=['order_date', 'total_sales', 'price'], inplace=True)

    # Sentiment analysis using VADER
    analyzer = SentimentIntensityAnalyzer()
    def get_sentiment(text):
        score = analyzer.polarity_scores(str(text))['compound']
        if score >= 0.05:
            return 'positive'
        elif score <= -0.05:
            return 'negative'
        else:
            return 'neutral'
    data['sentiment_label'] = data['text_review'].apply(get_sentiment)

    # Sidebar
    st.sidebar.title("Filters")
    selected_region = st.sidebar.selectbox("Select Region", options=["All"] + sorted(data['region'].dropna().unique().tolist()))
    filtered_data = data if selected_region == "All" else data[data['region'] == selected_region]

    # Show raw data
    st.subheader("📄 Raw Data")
    st.dataframe(filtered_data)

    # Sentiment chart
    st.subheader("😊 Sentiment Distribution")
    sentiment_counts = filtered_data['sentiment_label'].value_counts()
    st.bar_chart(sentiment_counts)

    # Time Series Forecasting
    st.subheader("📈 Sales Forecast")
    ts = filtered_data.groupby('order_date')['total_sales'].sum().reset_index()
    ts.columns = ['ds', 'y']

    if len(ts) > 10:
        model = Prophet()
        model.fit(ts)
        future = model.make_future_dataframe(periods=7)
        forecast = model.predict(future)
        fig1 = model.plot(forecast)
        st.pyplot(fig1)
    else:
        st.warning("Not enough data points to generate forecast.")

    # Anomaly Detection
    st.subheader("🚨 Anomaly Detection")
    scaler = StandardScaler()
    ts_scaled = scaler.fit_transform(ts[['y']])
    iso = IsolationForest(contamination=0.1, random_state=42)
    ts['anomaly'] = iso.fit_predict(ts_scaled)
    anomalies = ts[ts['anomaly'] == -1]
    st.dataframe(anomalies)

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=ts, x='ds', y='y', ax=ax2, label='Sales')
    sns.scatterplot(data=anomalies, x='ds', y='y', color='red', label='Anomaly', ax=ax2)
    plt.title("Anomaly Detection in Sales")
    st.pyplot(fig2)

    # Price Optimization
    st.subheader("💰 Price Optimization")
    price_avg_sales = filtered_data.groupby('price')['total_sales'].mean().reset_index()
    optimal_price = price_avg_sales.sort_values(by='total_sales', ascending=False).iloc[0]['price']
    st.success(f"📌 Suggested Optimal Price: ₹{optimal_price}")

    # Region Sales
    st.subheader("🌍 Region-wise Sales")
    region_sales = data.groupby('region')['total_sales'].sum()
    st.bar_chart(region_sales)

    if st.button("🔙 Back to Home"):
        st.session_state.page = 'home'
