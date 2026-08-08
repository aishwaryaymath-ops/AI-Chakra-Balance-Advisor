"""
Streamlit web interface for the AI Chakra Balance Advisor.

Run with:
    streamlit run app.py
"""

import time
import torch
import streamlit as st
from chakra_advisor import (
    load_classifier,
    find_chakra,
    get_advice,
    CHAKRA_LABELS,
)

st.set_page_config(page_title="AI Chakra Balance Advisor", page_icon="🧘", layout="centered")

st.title("🧘 AI Chakra Balance Advisor")
st.caption(
    "A GPU-accelerated NLP tool that reflects on what you're going through "
    "and suggests a chakra (per traditional chakra philosophy) that may need balancing. "
    "This is a wellness/mindfulness reflection tool, not medical advice."
)


@st.cache_resource
def get_model():
    device = 0 if torch.cuda.is_available() else -1
    return load_classifier(device), device


classifier, device_used = get_model()
st.sidebar.write(f"Running on: **{'GPU (CUDA)' if device_used == 0 else 'CPU'}**")

user_input = st.text_area(
    "Describe what's going on in your life right now:",
    placeholder="e.g. I've been anxious about money and can't sleep at night...",
    height=120,
)

if st.button("Find My Chakra Imbalance", type="primary"):
    if not user_input.strip():
        st.warning("Please describe what's going on first.")
    else:
        start = time.time()
        chakra, score, full_result = find_chakra(classifier, user_input)
        elapsed = time.time() - start

        advice = get_advice(chakra)

        st.markdown(f"## Suggested: **{chakra} Chakra**")
        st.progress(min(score, 1.0))
        st.write(f"Confidence: **{score * 100:.1f}%**  |  Inference time: **{elapsed:.2f}s**")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Associated colour:** {advice['color']}")
            st.markdown(f"**Suggestion:** {advice['tip']}")
        with col2:
            st.markdown(f"**Affirmation:**")
            st.info(advice["affirmation"])

        with st.expander("See full model confidence breakdown"):
            for label, sc in zip(full_result["labels"], full_result["scores"]):
                st.write(f"{label}: {sc * 100:.1f}%")

st.divider()
st.caption(
    "Built as part of the Presidency School of AI and Advanced Studies — "
    "Summer Internship Program 2026 Capstone Project. "
    "Model: facebook/bart-large-mnli (zero-shot classification), running on NVIDIA GPU."
)
