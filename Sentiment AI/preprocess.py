
# ==========================================
# SENTIMENT AI - DATASET EXPLORATION
# ==========================================

import pandas as pd

# Load our training dataset
df = pd.read_csv("dataset/train.csv")

# Display first 10 examples
print("\n===== FIRST 10 EXAMPLES =====")
print(df.head(10))

# Display dataset dimensions
print("\n===== DATASET SIZE =====")
print("Total rows and columns:", df.shape)

# Display column information
print("\n===== COLUMN INFORMATION =====")
print(df.info())

# Display emotion distribution
print("\n===== EMOTION DISTRIBUTION =====")

emotion_names = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

print(df["label"].value_counts().sort_index())

print("\n===== EMOTION LABELS =====")

for number, emotion in enumerate(emotion_names):
    print(number, "=", emotion)

print("\nDataset exploration completed!")

# ==========================================
# TEXT PREPROCESSING
# ==========================================

import re

# Function to clean text
def clean_text(text):

    # Step 1: Convert text to lowercase
    text = text.lower()

    # Step 2: Remove unnecessary punctuation
    text = re.sub(r"[^a-z\s']", "", text)

    # Step 3: Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Apply cleaning to our dataset
df["clean_text"] = df["text"].apply(clean_text)


# Display original and cleaned text
print("\n===== TEXT PREPROCESSING RESULTS =====")

for i in range(5):
    print("\nOriginal:", df["text"][i])
    print("Cleaned: ", df["clean_text"][i])

print("\nText preprocessing completed successfully!")

# ==========================================
# TF-IDF - TEXT TO NUMBERS
# ==========================================

from sklearn.feature_extraction.text import TfidfVectorizer

# Create our TF-IDF vectorizer
vectorizer = TfidfVectorizer(max_features=5000)

# Convert cleaned sentences into numerical features
X = vectorizer.fit_transform(df["clean_text"])

# Display results
print("\n===== TF-IDF RESULTS =====")

print("Original sentences:", len(df))

print("Numerical matrix shape:", X.shape)

# Display some words learned by TF-IDF
print("\n===== FIRST 20 FEATURES =====")

print(vectorizer.get_feature_names_out()[:20])

# Display numerical values for the first sentence
print("\n===== FIRST SENTENCE NUMERICAL VALUES =====")

print("\n===== IMPORTANT WORD VALUES =====")

first_sentence = X[0]
feature_names = vectorizer.get_feature_names_out()

for position, (index, value) in enumerate(
    zip(first_sentence.indices, first_sentence.data)
):
    print(feature_names[index], "=", round(value, 3))

    if position == 9:
        break