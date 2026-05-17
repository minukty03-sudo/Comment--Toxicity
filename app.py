# --- CLEAN LOGS (MUST BE FIRST) ---
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# --- IMPORTS ---
import streamlit as st
import pandas as pd
import numpy as np
import re
import pickle
import tensorflow as tf
from keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
import seaborn as sns

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Comment Toxicity Analysis Dashboard",
    layout="wide",
    page_icon="🛡️"
)

# --- CONSTANTS ---
MAX_LEN = 150 
TARGET_COLS = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']

# --- TEXT CLEANING ---
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# --- LOAD MODEL + TOKENIZER ---
@st.cache_resource
def load_all():
    try:
        base_path = os.path.dirname(os.path.abspath(__file__))

        model_path = os.path.join(base_path, 'toxicity_model', 'best_toxicity_model.h5')
        tokenizer_path = os.path.join(base_path, 'toxicity_model', 'tokenizer.pkl')

        if not os.path.exists(model_path):
            return "❌ Model file missing", None

        if not os.path.exists(tokenizer_path):
            return None, "❌ Tokenizer file missing"

        model = tf.keras.models.load_model(model_path)

        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)

        return model, tokenizer

    except Exception as e:
        return f"⚠️ Error: {e}", None

# --- PREDICTION ---
def predict_logic(text_list, model, tokenizer):
    cleaned = [clean_text(t) for t in text_list]
    seqs = tokenizer.texts_to_sequences(cleaned)
    pad = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")
    return model.predict(pad)

# --- INITIALIZE ---
best_model, tokenizer = None, None
load_error = None

init_res = load_all()

if isinstance(init_res[0], str):
    load_error = init_res[0]
elif isinstance(init_res[1], str):
    load_error = init_res[1]
else:
    best_model, tokenizer = init_res

# --- SIDEBAR ---
with st.sidebar:
    st.subheader("📖 Sample Test Cases")
    sample_comments = {
        "Custom": "",
        "Clean": "This is a very helpful explanation, thank you!",
        "Toxic": "You are an absolute idiot and I hate you.",
        "Obscene": "Shut the f*** up and go away.",
        "Threat": "I will find you and I will hurt you.",
        "Identity Hate": "Stop being so racist, it's disgusting."
    }
    sample_choice = st.selectbox("Pick a sample:", list(sample_comments.keys()))

# --- MAIN UI ---
st.title("🚨 Comment Toxicity Analysis Dashboard")

# --- ERROR HANDLING ---
if load_error:
    st.error(load_error)
    st.warning("⚠️ Application is in standby mode.")
    st.stop()

# --- TABS ---
tab1, tab2 = st.tabs(["✍️ Real-time Analysis", "📈 Model Insight"])

# ================= TAB 1 =================
with tab1:
    input_text = st.text_area(
        "✍️ Enter a comment to analyze:",
        value=sample_comments[sample_choice],
        height=150
    )

    if st.button("Analyze Content"):
        if input_text:
            probs = predict_logic([input_text], best_model, tokenizer)[0]

            toxic_flags = [TARGET_COLS[i] for i, p in enumerate(probs) if p > 0.5]
            warning_flags = [TARGET_COLS[i] for i, p in enumerate(probs) if 0.2 < p <= 0.5]

            st.subheader("🏁 Final Prediction")

            if toxic_flags:
                st.error(f"🚩 TOXIC: {', '.join(toxic_flags)}")
            elif warning_flags:
                st.warning(f"⚠️ WARNING: {', '.join(warning_flags)}")
            else:
                st.success("✅ CLEAN CONTENT")

            col1, col2 = st.columns(2)

            with col1:
                df = pd.DataFrame({
                    "Category": TARGET_COLS,
                    "Score": probs
                })
                st.dataframe(df)

            with col2:
                fig, ax = plt.subplots()
                sns.barplot(x=TARGET_COLS, y=probs, ax=ax)
                ax.set_ylim(0, 1)
                plt.xticks(rotation=45)
                st.pyplot(fig)

# ================= TAB 2 =================
with tab2:
    st.header("📈 Model Insight")

    st.markdown("""
    ### 🏆 Best Model: LSTM
    
    - Captures sequence context better  
    - Understands word order  
    - Higher accuracy than CNN  
    """)

    data = pd.DataFrame({
        "Category": TARGET_COLS,
        "CNN": [0.97, 0.98, 0.98, 0.94, 0.98, 0.95],
        "LSTM": [0.98, 0.98, 0.98, 0.95, 0.98, 0.96]
    })

    fig, ax = plt.subplots()
    data.set_index("Category").plot(kind="bar", ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.info("Model uses LSTM for better context understanding.")