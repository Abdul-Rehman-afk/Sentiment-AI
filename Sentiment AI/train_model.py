
import pandas as pd
import re
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# STEP 1: LOAD DATASETS
# ==========================================

print("\nLoading datasets...")

train_df = pd.read_csv("dataset/train.csv")
val_df = pd.read_csv("dataset/validation.csv")
test_df = pd.read_csv("dataset/test.csv")

print("Training examples:", len(train_df))
print("Validation examples:", len(val_df))
print("Testing examples:", len(test_df))


# ==========================================
# STEP 2: CLEAN TEXT
# ==========================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s']", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


train_df["clean_text"] = train_df["text"].apply(clean_text)
val_df["clean_text"] = val_df["text"].apply(clean_text)
test_df["clean_text"] = test_df["text"].apply(clean_text)

print("\nText cleaning completed!")


# ==========================================
# STEP 3: TF-IDF TEXT CONVERSION
# ==========================================

print("\nConverting text into numerical features...")

vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(train_df["clean_text"])
X_val = vectorizer.transform(val_df["clean_text"])
X_test = vectorizer.transform(test_df["clean_text"])

y_train = train_df["label"]
y_val = val_df["label"]
y_test = test_df["label"]

print("TF-IDF conversion completed!")
print("Training matrix shape:", X_train.shape)


# ==========================================
# STEP 4: TRAIN THE AI MODEL
# ==========================================

print("\nTraining emotion recognition model...")

model = MultinomialNB()

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# STEP 5: VALIDATE THE MODEL
# ==========================================

print("\n========== VALIDATION RESULTS ==========")

val_predictions = model.predict(X_val)

val_accuracy = accuracy_score(y_val, val_predictions)

print("Validation Accuracy:",
      round(val_accuracy * 100, 2), "%")

print("\nClassification Report:")

emotion_names = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

print(classification_report(
    y_val,
    val_predictions,
    labels=[0, 1, 2, 3, 4, 5],
    target_names=emotion_names,
    zero_division=0
))


# ==========================================
# STEP 6: TEST THE MODEL
# ==========================================

print("\n========== TEST RESULTS ==========")

test_predictions = model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)

print("Test Accuracy:",
      round(test_accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1, 2, 3, 4, 5],
    target_names=emotion_names,
    zero_division=0
))


# ==========================================
# STEP 7: SAVE THE TRAINED MODEL
# ==========================================

print("\nSaving trained model...")

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/emotion_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\n===================================")
print("AI MODEL SAVED SUCCESSFULLY!")
print("===================================")

print("\nSaved files:")
print("1. model/emotion_model.pkl")
print("2. model/tfidf_vectorizer.pkl")

print("\nPROJECT TRAINING COMPLETED!")
