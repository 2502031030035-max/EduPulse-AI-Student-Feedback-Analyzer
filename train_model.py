
from pathlib import Path

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).parent
DATA = ROOT / "data" / "feedback.csv"
MODEL = ROOT / "sentiment_model.joblib"


def train():
    # 1. Load dataset
    df = pd.read_csv(DATA)

    # 2. Check required columns
    required_columns = {"feedback", "sentiment"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "CSV must contain 'feedback' and 'sentiment' columns."
        )

    df = df.dropna(subset=["feedback", "sentiment"])

    X = df["feedback"].astype(str).str.strip()
    y = df["sentiment"].astype(str).str.strip()

    print("Total feedback records:", len(df))
    print("\nSentiment distribution:")
    print(y.value_counts())

    # 3. Check exact duplicate feedback
    print("\nExact duplicate feedback:", X.duplicated().sum())

    # 4. Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # 5. Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    # 6. Train using training data
    model.fit(X_train, y_train)

    # 7. Evaluate using unseen test data
    predictions = model.predict(X_test)

    test_accuracy = accuracy_score(y_test, predictions)

    print("\nTest Accuracy:", round(test_accuracy, 3))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # 8. Check similarity between test and training feedback
    similarity_vectorizer = TfidfVectorizer(
        lowercase=True,
        analyzer="char",
        ngram_range=(3, 5)
    )

    train_vectors = similarity_vectorizer.fit_transform(X_train)
    test_vectors = similarity_vectorizer.transform(X_test)

    similarities = cosine_similarity(test_vectors, train_vectors)
    highest_similarities = similarities.max(axis=1)

    similar_count = (highest_similarities >= 0.85).sum()

    print("\nSimilarity Check:")
    print(
        "Test feedback with a highly similar training example:",
        similar_count,
        "out of",
        len(X_test)
    )

    # 9. Train final model using the complete dataset
    model.fit(X, y)

    # 10. Save model in the format used by app.py
    joblib.dump(
        {
            "model": model,
            "test_accuracy": test_accuracy
        },
        MODEL
    )

    print("\nModel training completed successfully!")
    print("Saved model to:", MODEL)


if __name__ == "__main__":
    train()
