"""Train a TF-IDF + Logistic Regression classifier and save artifacts.


Produces:
- artifacts/tfidf_vectorizer.pkl
- artifacts/trained_model.pkl
- artifacts/metrics.json
- artifacts/confusion_matrix.png
- artifacts/report.txt
"""


from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns




DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tickets.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)




def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    if 'text' not in df.columns or 'category' not in df.columns:
        raise ValueError("tickets.csv must have 'text' and 'category' columns")
    df = df.dropna(subset=['text','category']).reset_index(drop=True)
    return df




def train(test_size=0.2, random_state=42):
    df = load_data()
    X = df['text'].astype(str)
    y = df['category'].astype(str)


    X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=test_size, stratify=y, random_state=random_state
    )


    # Pipeline: TF-IDF + Logistic Regression
    pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
    ("clf", LogisticRegression(max_iter=200))
    ])


    pipeline.fit(X_train, y_train)


    # Predict on validation
    y_pred = pipeline.predict(X_val)


    acc = accuracy_score(y_val, y_pred)
    report = classification_report(y_val, y_pred, output_dict=True)
    cm = confusion_matrix(y_val, y_pred, labels=pipeline.classes_)


    # Save artifacts
    joblib.dump(pipeline.named_steps['tfidf'], ARTIFACTS_DIR / 'tfidf_vectorizer.pkl')
    joblib.dump(pipeline.named_steps['clf'], ARTIFACTS_DIR / 'trained_model.pkl')


    # Save metrics
    metrics = {"accuracy": float(acc), "report": report, "classes": list(pipeline.classes_)}
    with open(ARTIFACTS_DIR / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)


    # Save textual report
    with open(ARTIFACTS_DIR / 'report.txt', 'w') as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(classification_report(y_val, y_pred))


    # Plot confusion matrix
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=pipeline.classes_, yticklabels=pipeline.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / 'confusion_matrix.png')
    plt.close()


    print(f"Training finished. Accuracy: {acc:.4f}")
    print(f"Artifacts saved to: {ARTIFACTS_DIR}")



train()