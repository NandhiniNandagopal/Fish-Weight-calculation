import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# ---------- Page config ----------
st.set_page_config(
    page_title="Fish Weight Predictor",
    page_icon="🐟",
    layout="centered"
)

# ---------- Header ----------
st.markdown(
    """
    <h1 style='text-align: center;'>🐟 Fish Weight Prediction</h1>
    <p style='text-align: center; color: grey;'>
    Polynomial Regression based on fish length
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------- Load data ----------
data = pd.read_csv("Fish.csv")

# ---------- Sidebar ----------
st.sidebar.header("⚙️ Model Settings")
st.sidebar.write("Polynomial Degree")
degree = st.sidebar.slider("Degree", 1, 5, 2)

st.sidebar.divider()
st.sidebar.write("Dataset Info")
st.sidebar.metric("Total Records", len(data))
st.sidebar.metric("Min Length1", round(data["Length1"].min(), 2))
st.sidebar.metric("Max Length1", round(data["Length1"].max(), 2))

# ---------- Model ----------
X = data[['Length1']].values
y = data['Weight'].values

poly = PolynomialFeatures(degree=degree)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

# ---------- Main UI ----------
st.subheader("📏 Enter Fish Length")

col1, col2 = st.columns(2)

with col1:
    length_input = st.number_input(
        "Length1 (cm)",
        min_value=float(X.min()),
        max_value=float(X.max()),
        value=float(X.mean()),
        step=0.1
    )

with col2:
    st.info("Prediction updates instantly")

# ---------- Prediction ----------
length_poly = poly.transform([[length_input]])
predicted_weight = model.predict(length_poly)

st.markdown(
    f"""
    <div style='
        background-color:#0e1117;
        padding:20px;
        border-radius:10px;
        text-align:center;
        font-size:22px;
    '>
    Predicted Fish Weight <br>
    <b>{predicted_weight[0]:.2f} grams</b>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------- Plot ----------
st.subheader("📈 Regression Curve")

X_curve = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
X_curve_poly = poly.transform(X_curve)
y_curve = model.predict(X_curve_poly)

fig, ax = plt.subplots()
ax.scatter(X, y)
ax.plot(X_curve, y_curve)
ax.set_xlabel("Length1 (cm)")
ax.set_ylabel("Weight (grams)")
ax.set_title(f"Polynomial Regression (Degree = {degree})")

st.pyplot(fig)

# ---------- Dataset preview ----------
with st.expander("📂 View Dataset"):
    st.dataframe(data)
