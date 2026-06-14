from flask import Flask, render_template, request, jsonify
import joblib
import re
import pandas as pd
from scipy.sparse import hstack
from preprocess import clean_text
from feature_engineering import url_based_features

app = Flask(__name__)

# Load the trained model and vectorizer
try:
    model = joblib.load('model.joblib')
    vectorizer = joblib.load('vectorizer.joblib')
except Exception as e:
    print(f"Error loading model files: {e}")
    model = None
    vectorizer = None

def extract_urls(text):
    return re.findall(r'https?://[^\s]+', text)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not vectorizer:
        return jsonify({'error': 'Model not loaded on server'}), 503

    data = request.get_json()
    raw_text = data.get('text', '')

    if not raw_text.strip():
        return jsonify({'error': 'No text provided'}), 400

    # 1. Preprocess text
    cleaned = clean_text(raw_text)
    text_vec = vectorizer.transform([cleaned])

    # 2. Extract URL features
    urls = extract_urls(raw_text)
    url_feat_dict = url_based_features(urls)
    
    # Convert dict to DataFrame in specific order to match training
    url_df = pd.DataFrame([url_feat_dict])
    # Ensure column order matches training: num_urls, contains_ip, avg_url_length, avg_dots
    url_df = url_df[['num_urls', 'contains_ip', 'avg_url_length', 'avg_dots']]

    # 3. Combine Features
    X_final = hstack([text_vec, url_df])

    # 4. Predict
    prediction = model.predict(X_final)[0]
    label = "Spam/Phishing" if prediction == 1 else "Legitimate (Ham)"
    confidence = max(model.predict_proba(X_final)[0]) * 100

    return jsonify({
        'prediction': label,
        'is_spam': int(prediction),
        'confidence': f"{confidence:.2f}%"
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000, host="0.0.0.0")