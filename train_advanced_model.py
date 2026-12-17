import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Loading dataset...")

# Load dataset
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine dataset
data = pd.concat([fake, true], axis=0)

# Shuffle dataset
data = data.sample(frac=1).reset_index(drop=True)

# Use text column
X = data["text"]
y = data["label"]

print("Splitting dataset...")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Vectorizing text...")

# Advanced TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    max_features=50000,
    ngram_range=(1,2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training advanced model...")

# Advanced classifier (much better than logistic regression)
model = PassiveAggressiveClassifier(max_iter=1000)

model.fit(X_train_vec, y_train)

print("Testing model...")

# Predict
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nSaving model...")

# Save model
pickle.dump(model, open("advanced_fake_news_model.pkl", "wb"))

# Save vectorizer
pickle.dump(vectorizer, open("advanced_fake_news_vectorizer.pkl", "wb"))

print("\nDONE — Advanced model saved successfully")