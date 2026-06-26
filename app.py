import streamlit as st
import joblib
import pandas as pd


# Page configuration
st.set_page_config(
    page_title="Iris Flower Prediction",
    page_icon="🌸",
    layout="wide"
)

# Load model
model = joblib.load("iris_model.pkl")

# Species names
species = [
    "Setosa",
    "Versicolor",
    "Virginica"
]

# Title
st.title("🌸 Iris Flower Prediction System")

st.markdown("""
This application predicts the species of an iris flower using a machine learning model.
""")

# Sidebar
st.sidebar.header("Flower Measurements")

sepal_length = st.sidebar.slider(
    "Sepal Length",
    4.0, 8.0, 5.5
)

sepal_width = st.sidebar.slider(
    "Sepal Width",
    2.0, 5.0, 3.0
)

petal_length = st.sidebar.slider(
    "Petal Length",
    1.0, 7.0, 4.0
)

petal_width = st.sidebar.slider(
    "Petal Width",
    0.1, 3.0, 1.0
)

# Create dataframe
input_data = pd.DataFrame({
    "Sepal Length":[sepal_length],
    "Sepal Width":[sepal_width],
    "Petal Length":[petal_length],
    "Petal Width":[petal_width]
})

st.subheader("Input Values")

st.dataframe(input_data)

# Prediction
if st.button("Predict Flower Species"):

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    st.success(
        f"Predicted Species: {species[prediction[0]]}"
    )

    st.subheader("Prediction Probabilities")

    prob_df = pd.DataFrame(
        probability,
        columns=species
    )

    st.dataframe(prob_df)

    st.bar_chart(prob_df.T)

