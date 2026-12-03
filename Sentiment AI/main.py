
import joblib
import re

# ==========================================
# STEP 1: LOAD TRAINED MODEL
# ==========================================

print("\nLoading Emotion Recognition AI...")

model = joblib.load("model/emotion_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

print("AI Model Loaded Successfully!")


# ==========================================
# STEP 2: DEFINE EMOTION LABELS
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
# STEP 3: CLEAN USER MESSAGE
# ==========================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s']", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================================
# STEP 4: PREDICT EMOTION
# ==========================================

def predict_emotion(message):

    cleaned_message = clean_text(message)

    if not cleaned_message:
        print("\nPlease enter a valid message!")
        return

    numerical_message = vectorizer.transform([cleaned_message])

    prediction = model.predict(numerical_message)[0]

    probabilities = model.predict_proba(numerical_message)[0]

    emotion = emotion_names[int(prediction)]

    confidence = max(probabilities) * 100

    print("\n========== AI PREDICTION ==========")

    print("Your Message:", message)

    print("Predicted Emotion:", emotion)

    print("Confidence:", round(confidence, 2), "%")

    print("\nAll Emotion Probabilities:")

    for index, probability in enumerate(probabilities):
        print(
            emotion_names[index],
            ":",
            round(probability * 100, 2),
            "%"
        )

    print("===================================")


# ==========================================
# STEP 5: MAIN PROGRAM
# ==========================================

print("\n===================================")
print("   EMOTION RECOGNITION SYSTEM")
print("===================================")

print("\nType a message to detect its emotion.")
print("Type 'exit' to close the program.")

while True:

    user_message = input("\nEnter your message: ")

    if user_message.lower().strip() == "exit":
        print("\nThank you for using Emotion AI!")
        break

    predict_emotion(user_message)
