
import streamlit as st
import joblib
import re

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Emotion Recognition AI",
    page_icon="😊",
    layout="centered"
)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load("model/emotion_model.pkl")
    vectorizer = joblib.load("model/tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# ==========================================
# EMOTION LABELS
# ==========================================

emotion_names = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s']", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ==========================================
# APPLICATION DESIGN
# ==========================================

st.title("😊 Emotion Recognition System")

st.write(
    "Welcome! Enter a message below and let AI "
    "predict the emotion expressed in the text."
)

st.divider()

# USER INPUT

# USER INPUT

if "message" not in st.session_state:
    st.session_state.message = ""

def clear_message():
    st.session_state.message = ""

user_message = st.text_area(
    "Enter your message:",
    placeholder="Example: I am feeling really happy today!",
    height=120,
    key="message"
)
# PREDICTION BUTTON

col1, col2 = st.columns(2)

with col1:
    detect_clicked = st.button(
        "Detect Emotion",
        type="primary",
        use_container_width=True
    )

with col2:
    st.button(
        "Clear",
        on_click=clear_message,
        use_container_width=True
    )

if detect_clicked:

    if not user_message.strip():
        st.warning("Please enter a message first!")

    else:
        cleaned_message = clean_text(user_message)

        if not cleaned_message:
            st.warning("Please enter a message containing English letters.")
        else:
            numerical_message = vectorizer.transform(
                [cleaned_message]
            )

            prediction = model.predict(
                numerical_message
            )[0]

            probabilities = model.predict_proba(
                numerical_message
            )[0]

            emotion = emotion_names[int(prediction)]

            confidence = max(probabilities) * 100

            st.divider()

            st.subheader("AI Prediction")

            st.success(f"Detected Emotion: {emotion}")

            st.write(
                f"Confidence: {confidence:.2f}%"
            )

            # SHOW ALL EMOTION PROBABILITIES

            st.subheader("Emotion Analysis")

            for index, probability in enumerate(probabilities):

                name = emotion_names[index]

                percentage = probability * 100

                st.write(
                    f"{name}: {percentage:.2f}%"
                )

                st.progress(float(probability))

            st.caption(
                "Note: Predictions are based on text patterns "
                "learned during training. They may not always "
                "reflect the writer's actual feelings."
            )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Developed using Python, Machine Learning, "
    "TF-IDF and Multinomial Naive Bayes."
)

# ==========================================
# ABOUT THE PROJECT
# ==========================================

st.divider()

st.header("About This Project")

st.write(
    """
    The Emotion Recognition System is a machine learning
    application that analyzes written text and predicts
    the emotion expressed in the message.

    It uses Natural Language Processing (NLP) techniques
    and a trained machine learning model to classify text
    into six different emotion categories.
    """
)

st.subheader("Supported Emotions")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("😊 Joy")
    st.write("😢 Sadness")

with col2:
    st.write("❤️ Love")
    st.write("😡 Anger")

with col3:
    st.write("😨 Fear")
    st.write("😮 Surprise")

st.divider()

st.subheader("Technologies Used")

st.write("""
- **Python:** Main programming language.
- **Pandas:** Dataset handling.
- **Scikit-learn:** Machine learning algorithms.
- **TF-IDF:** Text-to-numerical conversion.
- **Multinomial Naive Bayes:** Emotion classification.
- **Streamlit:** Graphical user interface.
""")

st.subheader("How Does It Work?")

st.write("""
1. User enters a text message.
2. The text is cleaned and preprocessed.
3. TF-IDF converts the text into numerical features.
4. The trained Naive Bayes model analyzes the features.
5. The system displays the predicted emotion and probabilities.
""")

st.info(
    "Note: The system predicts emotions based on patterns "
    "learned from training data. Its predictions may not "
    "always represent the writer's actual feelings."
)
