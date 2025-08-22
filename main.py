# Step 1: Import Libraries and Load the Model
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st

# Set page config for modern look
st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="auto"
)

# Custom CSS for modern style
st.markdown("""
    <style>
    .main {background-color: #f5f6fa;}
    .stTextArea textarea {
        background-color: #fffbe7;
        color: #222; /* Set text color to dark */
    }
    .sentiment-positive {color: #27ae60; font-weight: bold;}
    .sentiment-negative {color: #c0392b; font-weight: bold;}
    .footer {text-align: center; color: #888; font-size: 0.9em; margin-top: 2em;}
    </style>
""", unsafe_allow_html=True)

# Load the IMDB dataset word index
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

# Load the pre-trained model
model = load_model('imdb_rnn_model.h5')

# Step 2: Helper Functions
# Function to decode reviews
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

# Function to preprocess user input
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

# Step 3: Prediction Function
def predict_sentiment(review):
    preprocessed_review = preprocess_text(review)
    prediction = model.predict(preprocessed_review)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, prediction[0][0]

# Step 4: Streamlit app
st.title("IMDB Movie Review Sentiment Analysis")

# User input
user_input = st.text_area("Enter your movie review:", height=150, help="Type or paste your review here.")

if st.button("Analyze", use_container_width=True):
    if not user_input.strip():
        st.error("Please enter a review.")
    else:
        sentiment, confidence = predict_sentiment(user_input)
        if sentiment == 'Positive':
            st.markdown(f"<div class='sentiment-positive'>😊 Sentiment: {sentiment} &nbsp; | &nbsp; Confidence: {confidence:.2f}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='sentiment-negative'>😞 Sentiment: {sentiment} &nbsp; | &nbsp; Confidence: {confidence:.2f}</div>", unsafe_allow_html=True)
else:
    st.info("Please enter a review and click Analyze.")

st.markdown("<div class='footer'>Made with ❤️ using Streamlit & TensorFlow | 2025</div>", unsafe_allow_html=True)
