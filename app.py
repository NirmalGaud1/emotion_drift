import streamlit as st
from transformers import pipeline
import re

# Load the models (this will download them if not cached)
emotion_classifier = pipeline("text-classification", model="bhadresh-savani/distilbert-base-uncased-emotion")
sentiment_classifier = pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

# Function for sentence segmentation using regex
def split_into_sentences(text):
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    # Split on sentence-ending punctuation, handling common abbreviations
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s', text)
    return [s.strip() for s in sentences if s.strip()]

# Emoji mapping for visualization (based on paper's examples)
emoji_map = {
    'joy': '😊',
    'anger': '😠',
    'sadness': '😢',
    'fear': '😨',
    'love': '❤️',
    'surprise': '😲'
}

# Streamlit app
st.title("Emotion Drift Analyzer")

# User input
input_text = st.text_area("Enter your text:", height=200)

if st.button("Analyze"):
    if input_text:
        # Step 1: Sentence Segmentation
        sentences = split_into_sentences(input_text)
        
        if not sentences:
            st.write("No valid sentences found in the input text.")
        else:
            # Step 2: Emotion Classification
            emotions = [emotion_classifier(s)[0]['label'] for s in sentences]
            
            # Step 3: Emotion Timeline
            st.subheader("Emotion Timeline")
            timeline_data = {
                "Sentence Index": list(range(len(sentences))),
                "Sentence": sentences,
                "Predicted Emotion": emotions
            }
            st.table(timeline_data)
            
            # Emoji timeline for visual representation
            emoji_timeline = ' '.join([emoji_map.get(e, '❓') for e in emotions])
            st.write(emoji_timeline)
            
            # Step 4: Drift Score Calculation
            if len(emotions) > 1:
                num_changes = sum(1 for i in range(1, len(emotions)) if emotions[i] != emotions[i-1])
                drift_score = num_changes / (len(emotions) - 1)
                volatility = "High Emotional Volatility" if drift_score > 0.5 else "Low Emotional Volatility"
                st.subheader("Drift Score")
                st.write(f"{drift_score:.2f} ({volatility})")
            else:
                st.subheader("Drift Score")
                st.write("0.00 (Only one sentence; no drift possible)")
            
            # Step 5: Overall Sentiment Estimation
            overall_sentiment = sentiment_classifier(input_text)[0]['label']
            st.subheader("Overall Sentiment")
            st.write(overall_sentiment.upper())
    else:
        st.write("Please enter some text to analyze.")
