import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import numpy as np

# --- CONFIG ---
st.set_page_config(page_title="Presenter - Review Predictor", layout="centered")
MODEL_PATH = "../roberta_model"  

# --- LOAD MODEL (cached) ---
@st.cache_resource
def load_model(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    return tokenizer, model

try:
    tokenizer, model = load_model(MODEL_PATH)
    model_loaded = True
except Exception as e:
    tokenizer, model = None, None
    model_loaded = False
    load_error = str(e)

# --- SIMPLE UI ---
st.title("🔎 Sentiment Predictor — Presenter Mode")
st.write("Type a review and press Predict. The sentiment (Positive / Neutral / Negative) will be displayed.")

user_text = st.text_area("Enter review text", height=140)
predict_btn = st.button("Predict")

# --- PREDICTION LOGIC ---
if predict_btn:
    if not model_loaded:
        st.error("Model failed to load. Check MODEL_PATH. Error:\n" + load_error)
    elif not user_text.strip():
        st.warning("Please type some text to predict.")
    else:
        with st.spinner("Predicting..."):
            encoded = tokenizer(user_text, return_tensors='pt')
            output = model(**encoded)
            scores = softmax(output.logits[0].detach().numpy())
            labels = ['negative', 'neutral', 'positive']
            pred_idx = int(np.argmax(scores))
            pred_label = labels[pred_idx]

        color_map = {
            'positive': 'green',
            'neutral': 'blue',
            'negative': 'red'
        }
        color = color_map[pred_label]

        st.markdown(f"<h2 style='color:{color}; text-align:center;'>🧠 {pred_label.capitalize()}</h2>", unsafe_allow_html=True)

st.caption("Presenter mode — simplified predictor. (Model path: {})".format(MODEL_PATH))





 