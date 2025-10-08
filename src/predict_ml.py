"""
- load_artifacts(artifacts_dir)
- predict_single(text)
- predict_batch(input_csv_path, output_csv_path)
"""


from pathlib import Path
import joblib
import pandas as pd


ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / 'artifacts'




def load_artifacts(artifacts_dir=ARTIFACTS_DIR):
    vec = joblib.load(Path(artifacts_dir) / 'tfidf_vectorizer.pkl')
    clf = joblib.load(Path(artifacts_dir) / 'trained_model.pkl')
    # We'll reconstruct a small pipeline on the fly
    return vec, clf




def predict_single(text, artifacts_dir=ARTIFACTS_DIR):
    vec, clf = load_artifacts(artifacts_dir)
    X = vec.transform([text])
    pred = clf.predict(X)[0]
    proba = None
    if hasattr(clf, 'predict_proba'):
        proba = clf.predict_proba(X)[0].max()
    return {'prediction': pred, 'confidence': float(proba) if proba is not None else None}




def predict_batch(input_csv_path, output_csv_path, text_col='text', artifacts_dir=ARTIFACTS_DIR):
    df = pd.read_csv(input_csv_path)
    if text_col not in df.columns:
        raise ValueError(f"Input CSV must contain column '{text_col}'")
    vec, clf = load_artifacts(artifacts_dir)
    X = vec.transform(df[text_col].astype(str).tolist())
    preds = clf.predict(X)
    df['predicted_category'] = preds
    df.to_csv(output_csv_path, index=False)
    return df




if __name__ == '__main__':
    # quick local test
    res = predict_single("I need a refund for duplicate charge")
    print(res)