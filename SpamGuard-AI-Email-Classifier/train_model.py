import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "SMSSpamCollection"
STOP_WORDS = set(ENGLISH_STOP_WORDS)

def preprocess_text(message: str) -> str:
    message = str(message).lower()
    message = re.sub(r"[^a-zA-Z\s]", " ", message)
    tokens = message.split()
    tokens = [word for word in tokens if word not in STOP_WORDS]
    return " ".join(tokens)

def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Place the UCI "
            "'SMSSpamCollection' file inside the data folder."
        )

    print("Loading SMS Spam Collection dataset...")
    df = pd.read_csv(DATASET_PATH, sep="\t", names=["label", "message"], encoding="utf-8")
    df.drop_duplicates(inplace=True)
    df.dropna(subset=["label", "message"], inplace=True)
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df.dropna(subset=["label"], inplace=True)
    df["label"] = df["label"].astype(int)
    print("Total messages after duplicate removal:", len(df))

    X = df["message"].apply(preprocess_text)
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("Creating TF-IDF vectors...")
    vectorizer = TfidfVectorizer(max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("Training Multinomial Naive Bayes...")
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)
    print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
    print(classification_report(y_test, predictions, target_names=["Ham", "Spam"]))

    joblib.dump(model, BASE_DIR / "spam_model.pkl")
    joblib.dump(vectorizer, BASE_DIR / "tfidf_vectorizer.pkl")
    print("Training completed. Model files saved in:", BASE_DIR)

if __name__ == "__main__":
    main()
