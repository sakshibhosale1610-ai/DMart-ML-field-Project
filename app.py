
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model/dmart_model.pkl")

st.set_page_config(page_title="DMart ML Dashboard", layout="wide")

st.title("DMart Customer Purchase Prediction")
st.write("Machine Learning Prediction System")

st.subheader("Enter Customer Details")

customer = st.selectbox(
    "Customer Type",
    ["Regular", "Member", "Premium"]
)

category = st.selectbox(
    "Product Category",
    ["Grocery", "Clothing", "Electronics",
     "Home & Kitchen", "Beauty & Personal Care"]
)

price = st.number_input("Unit Price", min_value=1.0, value=100.0)
month = st.selectbox("Month", list(range(1, 13)))
hour = st.slider("Purchase Hour", 0, 23, 14)

if st.button("Predict Purchase"):

    data = pd.DataFrame([{
        "CustomerType": customer,
        "ProductCategory": category,
        "UnitPrice": price,
        "Month": month,
        "Hour": hour
    }])

    prediction = model.predict(data)[0]

    quantity = max(0, prediction)
    total = quantity * price

    st.success("Prediction Completed!")

    st.metric("Predicted Quantity", f"{quantity:.2f}")
    st.metric("Estimated Purchase Amount", f"₹{total:.2f}")
