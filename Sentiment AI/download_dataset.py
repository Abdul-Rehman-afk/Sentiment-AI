
# ==========================================
# SENTIMENT AI - DATASET DOWNLOADER
# ==========================================

from datasets import load_dataset

print("Downloading Emotion Dataset...")

# Download the DAIR.AI dataset
emotion_dataset = load_dataset("dair-ai/emotion")

print("\nDataset downloaded successfully!")

# Save training data
emotion_dataset["train"].to_pandas().to_csv(
    "dataset/train.csv", index=False
)

# Save validation data
emotion_dataset["validation"].to_pandas().to_csv(
    "dataset/validation.csv", index=False
)

# Save testing data
emotion_dataset["test"].to_pandas().to_csv(
    "dataset/test.csv", index=False
)

print("\nAll dataset files saved successfully!")

print("\nDataset Information:")
print("Training examples:", len(emotion_dataset["train"]))
print("Validation examples:", len(emotion_dataset["validation"]))
print("Testing examples:", len(emotion_dataset["test"]))

print("\nAvailable emotions:")

emotion_names = emotion_dataset["train"].features["label"].names

for number, emotion in enumerate(emotion_names):
    print(number, ":", emotion)
