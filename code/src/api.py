from fastapi import FastAPI, HTTPException
import joblib
import re
from scipy.sparse import hstack, csr_matrix
from preprocess import clean_text
from feature_engineering import url_based_features
import pandas as pd

app = FastAPI()

# Load model and vectorizer at startup
try:
    model = joblib.load('model.joblib')
    vectorizer = joblib.load('vectorizer.joblib')
except Exception:
    model = None
    vectorizer = None

def extract_urls(text):
    return re.findall(r'https?://[^\s]+', text)

@app.get('/')
def home():
    return {'message': 'Phishing/Spam Detection API is running'}

@app.post('/predict')
def predict(data: dict):
    """
    Expects JSON: {"text": "raw email content here"}
    Returns: {"prediction": "ham" or "spam", "label": 0 or 1}
    """
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail='Model or vectorizer not loaded.')

    if 'text' not in data:
        raise HTTPException(status_code=422, detail="Missing 'text' field in request body.")

    raw_text = data['text']
    cleaned = clean_text(raw_text)

    # TF‑IDF vector
    text_vec = vectorizer.transform([cleaned])

    # URL features
    urls = extract_urls(raw_text)
    url_feat = url_based_features(urls)
    url_df = pd.DataFrame([url_feat])  # single row
    url_sparse = csr_matrix(url_df.values.astype(float))

    # Combine
    combined = hstack([text_vec, url_sparse])

    pred = model.predict(combined)[0]   # 0 = ham, 1 = spam
    label = 'spam' if pred == 1 else 'ham'
    return {'prediction': label, 'label': int(pred)}