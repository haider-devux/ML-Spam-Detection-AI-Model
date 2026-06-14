import joblib, re
from scipy.sparse import hstack, csr_matrix
from preprocess import clean_text
from feature_engineering import url_based_features

# Load saved model & vectorizer
model = joblib.load('model.joblib')
vectorizer = joblib.load('vectorizer.joblib')

# Take a real spam email from your dataset
text = "Win a free iPhone now! Click http://192.168.1.1/wow"
cleaned = clean_text(text)
urls = re.findall(r'https?://[^\s]+', text)

# See the TF-IDF vector (first 10 non-zero values)
tfidf_vec = vectorizer.transform([cleaned])
print("TF-IDF non-zero features:", tfidf_vec)

# See the URL features
url_feats = url_based_features(urls)
print("URL features:", url_feats)

# Combine and predict
url_sparse = csr_matrix([list(url_feats.values())])
combined = hstack([tfidf_vec, url_sparse])
pred = model.predict(combined)
print("Prediction:", pred)