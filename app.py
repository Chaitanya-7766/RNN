import streamlit as st
import numpy as np
import pandas as pd
from tensorflow import keras

st.set_page_config(page_title="RNN - Sequence Predictor", layout="centered")
st.title("🔁 Recurrent Neural Network (RNN)")
st.markdown("Predict the next values of a sine wave sequence using a simple RNN.")

SEQ_LEN = 20


@st.cache_resource
def load_data_and_train():
    x = np.linspace(0, 100, 1000)
    series = np.sin(x)

    X, Y = [], []
    for i in range(len(series) - SEQ_LEN):
        X.append(series[i:i + SEQ_LEN])
        Y.append(series[i + SEQ_LEN])
    X, Y = np.array(X).reshape(-1, SEQ_LEN, 1), np.array(Y)

    model = keras.Sequential([
        keras.layers.SimpleRNN(32, activation="tanh", input_shape=(SEQ_LEN, 1)),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(X, Y, epochs=5, verbose=0, batch_size=32)
    return model, series, history.history["loss"][-1]


with st.spinner("Training RNN..."):
    model, series, final_loss = load_data_and_train()

# ----------------------------------------------------------------------
# 1. Dataset Preview
# ----------------------------------------------------------------------
st.header("📊 Dataset Preview")
st.markdown("The model is trained on a sine wave sequence:")
st.line_chart(pd.DataFrame({"value": series}))
st.dataframe(pd.DataFrame({"value": series}).head(5), use_container_width=True)

# ----------------------------------------------------------------------
# 2. Model Training
# ----------------------------------------------------------------------
st.header("🏋️ Model Training")
st.success(f"RNN trained successfully! Final training loss (MSE): {final_loss:.5f}")

# ----------------------------------------------------------------------
# 3. Output - Old Data vs New Data Comparison
# ----------------------------------------------------------------------
st.header("🔮 Output")
st.markdown("Compare the **historical sequence** (old data) with the model's **forecasted future values** (new data).")

n_future = st.slider("Number of future steps to predict:", 5, 50, 20)

seed = list(series[-SEQ_LEN:])
preds = []
for _ in range(n_future):
    inp = np.array(seed[-SEQ_LEN:]).reshape(1, SEQ_LEN, 1)
    pred = model.predict(inp, verbose=0)[0][0]
    preds.append(pred)
    seed.append(pred)

col1, col2 = st.columns(2)
with col1:
    st.subheader("📁 Old Data (Historical)")
    st.line_chart(pd.DataFrame({"value": series[-100:]}))
with col2:
    st.subheader("🆕 New Data (Forecast)")
    st.line_chart(pd.DataFrame({"value": preds}))

st.markdown("**Combined view (historical + forecast):**")
combined = pd.DataFrame({
    "Historical": list(series) + [np.nan] * n_future,
    "Forecast": [np.nan] * len(series) + preds,
})
st.line_chart(combined)
