from dotenv import load_dotenv
import os
import streamlit as st
from transformers import pipeline

# Load environment variables (optional, not needed anymore for free use)
load_dotenv()

# Initialize local pipeline (Falcon 7B Instruct)
# ⚠️ This model is large. For testing, you might want a smaller one like "distilgpt2"
@st.cache_resource
def load_model():
    return pipeline(
        "text-generation",
        model="tiiuae/falcon-7b-instruct",
        device_map="auto"   # uses GPU if available, CPU otherwise
    )

generator = load_model()

# Streamlit UI
st.title("🦙 Falcon 7B Instruct - Local Inference")

# Text input
user_prompt = st.text_input("Enter your prompt:", "Explain generative AI in one sentence.")

# Temperature slider
temperature = st.slider(
    "Model temperature:",
    min_value=0.0,
    max_value=1.0,
    value=0.7,
    step=0.01,
    help="Controls randomness: 0 = deterministic, 1 = very creative"
)

# Run model
if user_prompt:
    with st.spinner("AI is thinking..."):
        response = generator(
            user_prompt,
            max_new_tokens=100,
            temperature=temperature,
            do_sample=True
        )
        st.write(response[0]["generated_text"])
