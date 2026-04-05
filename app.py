# ===============================
# IMPORT LIBRARIES
# ===============================
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(page_title="Vegan Product System", layout="wide")

# ===============================
# CSS (CLEAN UI)
# ===============================
st.markdown("""
<style>
body {background-color: #f5f7fb;}
.title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    color: #1f2937;
}
.card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.05);
    text-align: center;
}
.metric-value {
    font-size: 26px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# LOAD DATA
# ===============================
@st.cache_data
def load_data():
    return pd.read_excel("Vegan_Products.xlsx")

df = load_data()

# ===============================
# FEATURE ENGINEERING
# ===============================
df["Health_Score"] = df["Protein_g"] + df["Fiber_g"] - df["Sugar_g"]

# ===============================
# SIDEBAR FILTERS
# ===============================
st.sidebar.title("🔍 Filters")

category = st.sidebar.selectbox("Category", df["Category"].unique())
brand = st.sidebar.selectbox("Brand", df["Brand"].unique())
price = st.sidebar.slider("Max Price", 50, 1000, 500)
rating = st.sidebar.slider("Min Rating", 1.0, 5.0, 3.0)

filtered_df = df[
    (df["Category"] == category) &
    (df["Brand"] == brand) &
    (df["Price_INR"] <= price) &
    (df["Rating"] >= rating)
]

# ===============================
# HEADER
# ===============================
st.markdown("<div class='title'>🥗 Vegan Product Recommendation System</div>", unsafe_allow_html=True)

# ===============================
# TABS
# ===============================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dashboard",
    "🎯 Recommendation",
    "📈 Insights",
    "⚙️ ML Model"
])

# ===============================
# MODEL SETUP
# ===============================
features = ["Protein_g","Fat_g","Carbs_g","Fiber_g","Sugar_g","Price_INR"]

X = df[features]
y = (df["Rating"] >= 4.5).astype(int)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_scaled, y)

# ===============================
# DASHBOARD
# ===============================
with tab1:

    st.subheader("📊 Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.markdown(f"<div class='card'>📦<br>Products<br><div class='metric-value'>{len(filtered_df)}</div></div>", unsafe_allow_html=True)
    col2.markdown(f"<div class='card'>💰<br>Avg Price<br><div class='metric-value'>₹{int(filtered_df['Price_INR'].mean())}</div></div>", unsafe_allow_html=True)
    col3.markdown(f"<div class='card'>⭐<br>Avg Rating<br><div class='metric-value'>{filtered_df['Rating'].mean():.2f}</div></div>", unsafe_allow_html=True)
    col4.markdown(f"<div class='card'>📂<br>Categories<br><div class='metric-value'>{filtered_df['Category'].nunique()}</div></div>", unsafe_allow_html=True)

    st.markdown("### 📋 Product Table")
    st.dataframe(filtered_df, use_container_width=True)

    # DOWNLOAD BUTTON
    st.markdown("### 📥 Download Data")
    csv_dashboard = filtered_df.to_csv(index=False).encode()
    st.download_button("Download Filtered Data", csv_dashboard, "dashboard_data.csv")

# ===============================
# RECOMMENDATION
# ===============================
with tab2:

    st.subheader("🎯 Smart Recommendation")

    sample = X.sample(1)
    sample_scaled = scaler.transform(sample)

    knn = NearestNeighbors(n_neighbors=5)
    knn.fit(X_scaled)

    _, idx = knn.kneighbors(sample_scaled)
    rec = df.iloc[idx[0]][["Product_Name","Category","Rating","Price_INR"]]

    st.dataframe(rec, use_container_width=True)

    st.success("AI recommends similar products based on nutrition patterns.")

    # DOWNLOAD BUTTON
    st.markdown("### 📥 Download Recommendations")
    csv_rec = rec.to_csv(index=False).encode()
    st.download_button("Download Recommendations", csv_rec, "recommendations.csv")

# ===============================
# INSIGHTS (ENHANCED)
# ===============================
with tab3:

    st.subheader("📈 Insights Dashboard")

    col1, col2 = st.columns(2)

    # Category Performance
    with col1:
        category_avg = df.groupby("Category")["Rating"].mean().reset_index()

        fig1 = px.bar(
            category_avg,
            x="Category",
            y="Rating",
            text="Rating",
            title="Average Rating by Category"
        )
        fig1.update_traces(textposition='outside')
        fig1.update_layout(yaxis_range=[0,5])
        st.plotly_chart(fig1, use_container_width=True)

    # Price Trend
    with col2:
        sorted_df = df.sort_values("Price_INR")

        fig2 = px.line(
            sorted_df,
            x="Price_INR",
            y="Rating",
            title="Price vs Rating Trend"
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Top Products
    st.subheader("🏆 Top 5 Products")
    top_products = df.sort_values("Rating", ascending=False).head(5)[
        ["Product_Name","Category","Rating"]
    ]
    st.dataframe(top_products, use_container_width=True)

    # Nutrition Impact
    st.subheader("🥗 Nutrition Analysis")
    nutrition_avg = df[["Protein_g","Fiber_g","Sugar_g"]].mean()

    fig3 = px.bar(
        x=nutrition_avg.index,
        y=nutrition_avg.values,
        title="Average Nutrition Values"
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.success("""
    • High protein & fiber improve ratings  
    • Sugar negatively impacts quality  
    • Price is not always equal to quality  
    """)

# ===============================
# MODEL PANEL (ADVANCED)
# ===============================
with tab4:

    st.subheader("⚙️ Model Intelligence")

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec_score = recall_score(y_test, y_pred)

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{acc:.2f}")
    col2.metric("Precision", f"{prec:.2f}")
    col3.metric("Recall", f"{rec_score:.2f}")

    # Confusion Matrix
    st.subheader("📊 Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual")
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    # Feature Importance
    st.subheader("🔍 Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    fig_imp = px.bar(
        importance,
        x="Feature",
        y="Importance",
        text="Importance"
    )

    fig_imp.update_traces(textposition='outside')
    st.plotly_chart(fig_imp, use_container_width=True)

    # Explanation
    st.subheader("🧠 Model Explanation")

    st.info("""
    Random Forest is an ensemble model using multiple decision trees.

    ✔️ Improves accuracy  
    ✔️ Reduces overfitting  
    ✔️ Learns nutrition patterns  

    Key Drivers:
    - Protein & Fiber → Positive  
    - Sugar → Negative  
    """)

# ===============================
# FOOTER
# ===============================
st.markdown("---")
st.markdown("By - Vaishnavi Auti")