import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
from feature_engineering import build_url_features

def clean_text(text):
    """Very simple cleaning: lowercase only."""
    return text.lower()

def prepare_combined_features(df, test_size=0.2, vectorizer=None):
    """
    Prepare text (TF‑IDF) and URL features, split, and combine.
    Args:
        df: DataFrame with 'text', 'urls', 'label'
        test_size: fraction for test set
        vectorizer: if None, a new TfidfVectorizer is fitted on training data.
    Returns:
        X_train, X_test, y_train, y_test, vectorizer (fitted)
    """
    df = df.copy()
    df['cleaned_text'] = df['text'].apply(clean_text)

    X_text = df['cleaned_text']
    y = df['label']

    # Stratified split, preserving indices
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=test_size, random_state=42, stratify=y
    )

    # Build URL features for whole dataset, then subset by split indices
    all_url_features = build_url_features(df)
    url_train = all_url_features.loc[X_train_text.index]
    url_test = all_url_features.loc[X_test_text.index]

    # TF‑IDF
    if vectorizer is None:
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        tfidf_train = vectorizer.fit_transform(X_train_text)
    else:
        tfidf_train = vectorizer.transform(X_train_text)

    tfidf_test = vectorizer.transform(X_test_text)

    # Convert URL features (dense) to sparse and combine
    url_train_sparse = csr_matrix(url_train.values.astype(float))
    url_test_sparse = csr_matrix(url_test.values.astype(float))

    X_train = hstack([tfidf_train, url_train_sparse])
    X_test = hstack([tfidf_test, url_test_sparse])

    return X_train, X_test, y_train, y_test, vectorizer