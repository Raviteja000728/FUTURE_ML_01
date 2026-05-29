import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# ---------------------------
# PAGE CONFIG
# ---------------------------

st.set_page_config(
    page_title="Sales Demand Prediction",
    page_icon="📈",
    layout="wide"
)

# ---------------------------
# CUSTOM CSS
# ---------------------------

st.markdown("""
<style>

.main-title{
    font-size:40px;
    font-weight:bold;
    color:#00C8FF;
}

.metric-box{
    background:#262730;
    padding:15px;
    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# TITLE
# ---------------------------

st.markdown(
    "<p class='main-title'>📈 Sales Demand Prediction System</p>",
    unsafe_allow_html=True
)

st.write(
    "Predict future demand based on business conditions."
)

# ---------------------------
# TRAINING DATA
# ---------------------------

data = {
    "Product":[0,1,2,3,0,1,2,3,0,1,2,3],
    "Region":[0,1,2,3,1,2,3,0,2,3,0,1],
    "Season":[0,1,2,3,1,2,3,0,2,3,0,1],
    "Marketing":[20,40,60,80,30,50,70,90,40,60,80,100],
    "Price":[30000,20000,15000,5000,35000,22000,17000,6000,28000,21000,14000,5500],
    "Inventory":[200,400,600,800,250,450,650,850,300,500,700,900],
    "Discount":[5,10,15,20,8,12,18,25,7,14,19,22],
    "Sales":[120,180,250,400,150,220,300,450,170,240,320,470]
}

df = pd.DataFrame(data)

X = df.drop("Sales", axis=1)
y = df["Sales"]

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X, y)

# ---------------------------
# SIDEBAR
# ---------------------------

st.sidebar.header("Business Inputs")

product = st.sidebar.selectbox(
    "Product",
    ["Laptop","Mobile","Tablet","Headphones"]
)

region = st.sidebar.selectbox(
    "Region",
    ["North","South","East","West"]
)

season = st.sidebar.selectbox(
    "Season",
    ["Summer","Winter","Monsoon","Festival"]
)

marketing = st.sidebar.slider(
    "Marketing Budget (₹ Thousands)",
    10,
    100,
    50
)

price = st.sidebar.number_input(
    "Product Price (₹)",
    1000,
    100000,
    25000
)

inventory = st.sidebar.slider(
    "Inventory",
    50,
    1000,
    300
)

discount = st.sidebar.slider(
    "Discount %",
    0,
    50,
    10
)

# ---------------------------
# ENCODING
# ---------------------------

product_map = {
    "Laptop":0,
    "Mobile":1,
    "Tablet":2,
    "Headphones":3
}

region_map = {
    "North":0,
    "South":1,
    "East":2,
    "West":3
}

season_map = {
    "Summer":0,
    "Winter":1,
    "Monsoon":2,
    "Festival":3
}

input_df = pd.DataFrame({
    "Product":[product_map[product]],
    "Region":[region_map[region]],
    "Season":[season_map[season]],
    "Marketing":[marketing],
    "Price":[price],
    "Inventory":[inventory],
    "Discount":[discount]
})

# ---------------------------
# PREDICTION
# ---------------------------

predicted_sales = model.predict(input_df)[0]

revenue = predicted_sales * price

# ---------------------------
# DEMAND LEVEL
# ---------------------------

if predicted_sales < 180:
    demand = "Low 🔴"
elif predicted_sales < 320:
    demand = "Medium 🟡"
else:
    demand = "High 🟢"

# ---------------------------
# KPI SECTION
# ---------------------------

col1,col2,col3 = st.columns(3)

col1.metric(
    "Predicted Sales",
    f"{predicted_sales:.0f} Units"
)

col2.metric(
    "Revenue Forecast",
    f"₹ {revenue:,.0f}"
)

col3.metric(
    "Demand Level",
    demand
)

st.divider()

# ---------------------------
# INPUT SUMMARY
# ---------------------------

st.subheader("Business Scenario")

summary = pd.DataFrame({
    "Feature":[
        "Product",
        "Region",
        "Season",
        "Marketing",
        "Price",
        "Inventory",
        "Discount"
    ],
    "Value":[
        product,
        region,
        season,
        marketing,
        price,
        inventory,
        discount
    ]
})

st.dataframe(
    summary,
    use_container_width=True
)

# ---------------------------
# BUSINESS INSIGHTS
# ---------------------------

st.subheader("AI Business Insights")

if demand.startswith("High"):
    st.success(
        """
        Strong demand predicted.

        Increase inventory.

        Expand marketing campaigns.

        Maintain stock levels.
        """
    )

elif demand.startswith("Medium"):
    st.warning(
        """
        Moderate demand predicted.

        Consider promotional offers.

        Monitor inventory closely.
        """
    )

else:
    st.error(
        """
        Low demand predicted.

        Increase marketing.

        Offer discounts.

        Revisit pricing strategy.
        """
    )

# ---------------------------
# REVENUE BREAKDOWN
# ---------------------------

st.subheader("Revenue Analysis")

revenue_data = pd.DataFrame({
    "Metric":[
        "Predicted Sales",
        "Price per Unit",
        "Expected Revenue"
    ],
    "Value":[
        round(predicted_sales),
        price,
        round(revenue)
    ]
})

st.dataframe(
    revenue_data,
    use_container_width=True
)

# ---------------------------
# FOOTER
# ---------------------------

st.markdown("---")
st.caption(
    "Machine Learning Internship Project | Sales Demand Prediction System"
)
