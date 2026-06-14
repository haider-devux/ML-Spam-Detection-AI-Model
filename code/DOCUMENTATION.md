# Phishing/Spam Email Detection – Complete Code Documentation

## Table of Contents

1. [Overview](#overview)
2. [File Structure](#file-structure)
3. [Data Files](#data-files)
4. [Source Code Files](#source-code-files)
5. [Model Artifacts](#model-artifacts)
6. [Pipeline Flow](#pipeline-flow)

---

## Overview

This project is a **binary email classification system** that detects spam/phishing emails with **98.5% accuracy** and **98.48% F1-score**.

**Key Technologies:**

- **Language:** Python 3.x
- **ML Framework:** scikit-learn
- **API Server:** FastAPI
- **Data Format:** Email files (plain text headers + body)
- **Deployment:** Two frozen artifacts (vectorizer + model)

---

## File Structure

```
code/
├── requirements.txt                 # Python dependencies
├── DOCUMENTATION.md                 # This file
├── data/
│   ├── easy_ham/                   # 2551 legitimate emails
│   │   ├── 0001.ea7e79d3...
│   │   ├── 0002.b3120c4b...
│   │   └── ...
│   └── spam/                       # 501 spam emails
│       ├── 0001.xxxxx...
│       └── ...
└── src/
    ├── main.py                     # ⭐ Entry point - orchestrates entire pipeline
    ├── data_loader.py              # Reads email files, extracts text & URLs
    ├── feature_engineering.py      # Computes URL-based numerical features
    ├── preprocess.py               # Text cleaning, TF-IDF, feature combination
    ├── model.py                    # Model training, tuning, and saving
    ├── evaluate.py                 # Performance metrics on test set
    ├── api.py                      # FastAPI REST endpoint for predictions
    ├── test.py                     # Manual testing of saved model
    ├── vectorizer.joblib           # ⭐ Frozen TF-IDF vectorizer (5000 vocab)
    └── model.joblib                # ⭐ Frozen trained Logistic Regression
```

---

## Data Files

### `data/easy_ham/` and `data/spam/`

**Source:** Apache SpamAssassin Public Corpus

- **easy_ham/:** 2551 legitimate emails
- **spam/:** 501 malicious/spam emails
- **Format:** Raw email text files with headers and body

**Email File Anatomy:**

```
From: badguy@fake.com
Subject: You Won a Prize!
Date: Sun, 28 Feb 2003 10:35:42 +0000

[BLANK LINE HERE - body starts below]

Congratulations! You have won a free iPhone!
Click here to claim: http://192.168.0.5/win
Also visit: http://fake-bank.xyz
```

**How it's read:**

- File is split at the first `\n\n` (double newline)
- Headers are discarded
- Only the **body** (after blank line) is used for feature extraction
- URLs are extracted from the body

---

## Source Code Files

### 1. `main.py` ⭐ – Orchestrator (Entry Point)

**Purpose:** Runs the entire ML pipeline from data loading to model saving.

**Code Walkthrough:**

```python
from data_loader import load_spamassassin_data
from preprocess import prepare_combined_features
from model import train_logistic, tune_logistic, save_model
from evaluate import evaluate

def main():
    # STEP 1: Load all emails from disk
    print("Loading emails...")
    df = load_spamassassin_data('./../data/easy_ham', './../data/spam')
```

**Explanation:**

- Calls `load_spamassassin_data()` to read all email files
- Returns a pandas DataFrame with columns: `label` (0=ham, 1=spam), `text` (email body), `urls` (list of URLs)
- Result: **3052 total emails** (2551 ham, 501 spam)

```python
    # STEP 2: Create features and split into train/test
    print("Preprocessing and feature extraction...")
    X_train, X_test, y_train, y_test, vectorizer = prepare_combined_features(df)
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
```

**Explanation:**

- Calls `prepare_combined_features()` which:
  - Cleans text (lowercase)
  - Vectorizes using TF-IDF (5000 words)
  - Computes URL features (4 numerical values)
  - Combines both into (5004 columns)
  - Splits into 80% train (2441 rows), 20% test (611 rows)
- **Returns:**
  - `X_train`: sparse matrix (2441, 5004)
  - `X_test`: sparse matrix (611, 5004)
  - `y_train`: labels for training (0/1)
  - `y_test`: labels for testing (0/1)
  - `vectorizer`: fitted TfidfVectorizer object (frozen vocabulary)

```python
    # STEP 3: Train baseline model (no tuning)
    print("\n=== Baseline Logistic Regression ===")
    model_base = train_logistic(X_train, y_train)
    evaluate(model_base, X_test, y_test)
```

**Explanation:**

- Trains a Logistic Regression with default settings (C=1.0, balanced class weights)
- Evaluates on test set to get baseline performance
- **Expected Output:**
  ```
  Accuracy: 0.9853
  F1-Score: 0.9543
  ```

```python
    # STEP 4: Hyperparameter tuning using GridSearchCV
    print("\n=== Tuning with GridSearchCV ===")
    best_model = tune_logistic(X_train, y_train)
    evaluate(best_model, X_test, y_test)
```

**Explanation:**

- Calls `tune_logistic()` which:
  - Tests C values: [0.01, 0.1, 1, 10, 100]
  - Uses 5-fold cross-validation on training set
  - Scores using F1 (balances precision/recall)
  - Returns the best model (C=100)
- **Expected Output:**
  ```
  Best parameters: {'C': 100}
  Accuracy: 0.9951
  F1-Score: 0.9848
  ```

```python
    # STEP 5: Save model and vectorizer for production
    save_model(best_model, vectorizer)
    print("\nBest model saved as model.joblib, vectorizer saved as vectorizer.joblib")
```

**Explanation:**

- Saves two files:
  - `model.joblib`: trained Logistic Regression (weights + bias)
  - `vectorizer.joblib`: fitted TfidfVectorizer (vocabulary + IDF values)
- These files are loaded by `api.py` and `test.py` for inference

**How to Run:**

```bash
cd src
python main.py
```

---

### 2. `data_loader.py` – Data Loading & URL Extraction

**Purpose:** Reads raw email files and extracts text + URLs into a structured DataFrame.

**Code Walkthrough:**

```python
import os
import re
import pandas as pd

def extract_urls(text):
    """Extract all http/https URLs from a string."""
    url_pattern = r'https?://[^\s]+'
    return re.findall(url_pattern, text)
```

**Explanation:**

- **Regex Pattern:** `https?://[^\s]+`
  - `https?` – matches "http" or "https" (? makes 's' optional)
  - `://` – literal colon and slashes
  - `[^\s]+` – one or more non-whitespace characters (captures URL until space)
- **Returns:** List of URL strings found in text
- **Example:**
  ```
  Input: "Click http://scam.com or https://fake-bank.xyz now"
  Output: ['http://scam.com', 'https://fake-bank.xyz']
  ```

```python
def read_email_body(filepath):
    """Read raw email file and return the body (after the first blank line)."""
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    # Headers end at the first blank line
    parts = content.split('\n\n', 1)
    body = parts[1] if len(parts) > 1 else content
    return body
```

**Explanation:**

- Opens email file with UTF-8 encoding
- `errors='ignore'` – skips any non-decodable bytes (emails can have binary attachments)
- Splits content at first double newline (`\n\n`)
  - `parts[0]` = headers (From, Subject, Date, etc.)
  - `parts[1]` = body (the actual email content)
- If no blank line found (malformed email), returns entire content
- **Returns:** Only the email body string

```python
def load_spamassassin_data(ham_dir, spam_dir):
    """
    Load emails from ham and spam directories.
    Returns a DataFrame with columns: label (0=ham,1=spam), text, urls
    """
    data = []
    for label, directory in [(0, ham_dir), (1, spam_dir)]:
        for filename in os.listdir(directory):
            filepath = os.path.join(directory, filename)
            if os.path.isfile(filepath):
                body = read_email_body(filepath)
                urls = extract_urls(body)
                data.append({
                    'label': label,
                    'text': body,
                    'urls': urls
                })
    df = pd.DataFrame(data)
    print(f"Loaded {len(df)} emails: {df['label'].value_counts().to_dict()}")
    return df
```

**Explanation:**

- Iterates over both directories:
  - `ham_dir` with label=0
  - `spam_dir` with label=1
- For each email file:
  - Reads body using `read_email_body()`
  - Extracts URLs using `extract_urls()`
  - Stores as dict with keys: `label`, `text`, `urls`
- Converts list of dicts to pandas DataFrame
- Prints summary: `Loaded 3052 emails: {0: 2551, 1: 501}`
- **Returns:** DataFrame with 3052 rows, 3 columns

**Output DataFrame Example:**

```
   label                           text                                    urls
0      0   "Dear friend, let's meet tomorrow..."          []
1      1   "You won! Click here..."              ['http://192.168.1.1/win']
2      0   "Meeting scheduled for 3 PM..."       []
```

---

### 3. `feature_engineering.py` – URL Feature Extraction

**Purpose:** Convert URL lists into 4 numerical features that are predictive of spam.

**Code Walkthrough:**

```python
import pandas as pd
import re

def url_based_features(urls):
    """
    Given a list of URL strings, compute a small set of features.
    Returns a dict.
    """
    num_urls = len(urls)
    features = {'num_urls': num_urls}
```

**Explanation:**

- Takes a list of URL strings (from `extract_urls()`)
- Initialize features dict with the count of URLs
- **Feature 1: `num_urls`** – simply the length of URL list
  - Spam emails often contain multiple URLs (for redirects, tracking, etc.)

```python
    if num_urls == 0:
        features['contains_ip'] = 0
        features['avg_url_length'] = 0
        features['avg_dots'] = 0
        return features
```

**Explanation:**

- If no URLs found, all other features are 0
- This prevents division by zero errors
- Return early with default feature dict

```python
    contains_ip = 0
    total_length = 0
    total_dots = 0

    ip_pattern = re.compile(r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}')

    for url in urls:
        if ip_pattern.search(url):
            contains_ip = 1
```

**Explanation:**

- `ip_pattern` regex: `https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}`
  - Matches URLs with IP addresses like `http://192.168.1.1/...`
  - `\d{1,3}` = 1-3 digits, `\.` = literal dot
- If any URL contains an IP, set flag to 1
- **Feature 2: `contains_ip`** (binary: 0 or 1)
  - Phishers use IPs to hide domain registration
  - Real companies use registered domain names

```python
        total_length += len(url)
        # Count dots in the domain (after '://' and before next '/')
        domain_part = url.split('://')[-1].split('/')[0]
        total_dots += domain_part.count('.')

    n = num_urls
    features['contains_ip'] = contains_ip
    features['avg_url_length'] = total_length / n
    features['avg_dots'] = total_dots / n
    return features
```

**Explanation:**

- For each URL:
  - Add URL length to running total
  - Extract domain part:
    - Split by `://` and take last part → removes `http://` or `https://`
    - Split by `/` and take first part → removes path after domain
  - Count dots in domain → subdomain indicator
- **Feature 3: `avg_url_length`** – average characters per URL
  - Very short or very long URLs can be suspicious
- **Feature 4: `avg_dots`** – average dots in domain
  - Phishers use many subdomains: `login.secure.paypal.com.fake.xyz`
  - Real domains have fewer subdomains

**Example Calculation:**

```
URLs: ['http://192.168.1.1/win', 'http://free-money.xyz']

num_urls = 2
contains_ip = 1  (first URL has IP)

URL 1: 'http://192.168.1.1/win'
  - length: 27
  - domain: '192.168.1.1'
  - dots: 3

URL 2: 'http://free-money.xyz'
  - length: 24
  - domain: 'free-money.xyz'
  - dots: 1

avg_url_length = (27 + 24) / 2 = 25.5
avg_dots = (3 + 1) / 2 = 2.0

Result: {'num_urls': 2, 'contains_ip': 1, 'avg_url_length': 25.5, 'avg_dots': 2.0}
```

```python
def build_url_features(df):
    """
    Apply url_based_features to the 'urls' column and return a DataFrame of URL features.
    """
    url_feat_list = df['urls'].apply(url_based_features)
    return pd.DataFrame(list(url_feat_list))
```

**Explanation:**

- Takes the entire DataFrame
- Applies `url_based_features()` to each row's `urls` column
- Returns a DataFrame where each row has 4 columns: `num_urls`, `contains_ip`, `avg_url_length`, `avg_dots`
- **Example output:**
  ```
     num_urls  contains_ip  avg_url_length  avg_dots
  0         0            0             0.0       0.0
  1         2            1            25.5       2.0
  2         1            0            24.0       1.0
  ```

**Why These Features Matter:**

| Feature        | Ham Emails | Spam Emails | Signal                       |
| -------------- | ---------- | ----------- | ---------------------------- |
| num_urls       | 0-2        | 2-10+       | More = spam                  |
| contains_ip    | Rare       | Very Common | IP = strong spam signal      |
| avg_url_length | 20-40      | Varies      | Extreme lengths = suspicious |
| avg_dots       | 1-2        | 2-5+        | Many subdomains = phishing   |

---

### 4. `preprocess.py` – Text Processing & Feature Combination

**Purpose:** Clean emails, convert text to numerical vectors, and combine with URL features.

**Code Walkthrough:**

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
from feature_engineering import build_url_features

def clean_text(text):
    """Very simple cleaning: lowercase only."""
    return text.lower()
```

**Explanation:**

- Text cleaning is intentionally **minimal**
  - No removing punctuation (punctuation is informative)
  - No removing numbers
  - No stemming/lemmatization
- TfidfVectorizer handles:
  - Stopword removal (built-in)
  - Tokenization (word splitting)
  - Rare word filtering (via max_features)
- **Why minimal cleaning?**
  - Too aggressive cleaning loses information
  - TF-IDF is robust to noise
  - Saves computation time

```python
def prepare_combined_features(df, test_size=0.2, vectorizer=None):
    """
    Prepare text (TF‑IDF) and URL features, split, and combine.
    Args:
        df: DataFrame with 'text', 'urls', 'label'
        test_size: fraction for test set (default 0.2 = 20%)
        vectorizer: if None, a new TfidfVectorizer is fitted on training data.
    Returns:
        X_train, X_test, y_train, y_test, vectorizer (fitted)
    """
    df = df.copy()
    df['cleaned_text'] = df['text'].apply(clean_text)
```

**Explanation:**

- Makes a copy of DataFrame to avoid modifying original
- Adds new column `cleaned_text` with lowercased version of each email
- Stores original `text` for URL extraction

```python
    X_text = df['cleaned_text']
    y = df['label']

    # Stratified split, preserving indices
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=test_size, random_state=42, stratify=y
    )
```

**Explanation:**

- `X_text`: all cleaned email texts
- `y`: all labels (0/1)
- `train_test_split()` parameters:
  - `test_size=0.2` → 80% train, 20% test
  - `random_state=42` → reproducible split
  - `stratify=y` → maintains ham/spam ratio in both sets
- **Stratification ensures:**
  - Train: ~2441 emails (~80% of 3052)
  - Test: ~611 emails (~20% of 3052)
  - Ratio preserved: ~83% ham, ~17% spam in both

```python
    # Build URL features for whole dataset, then subset by split indices
    all_url_features = build_url_features(df)
    url_train = all_url_features.loc[X_train_text.index]
    url_test = all_url_features.loc[X_test_text.index]
```

**Explanation:**

- Computes URL features for **entire dataset first**
- Then subsets by the train/test split indices
- **Why this order?**
  - Ensures train and test use the same feature engineering logic
  - Avoids any data leakage from fitting statistics
  - URL features don't depend on training data anyway

```python
    # TF‑IDF
    if vectorizer is None:
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        tfidf_train = vectorizer.fit_transform(X_train_text)
    else:
        tfidf_train = vectorizer.transform(X_train_text)

    tfidf_test = vectorizer.transform(X_test_text)
```

**Explanation:**

- If `vectorizer` is None (first run):
  - Creates new TfidfVectorizer
  - `stop_words='english'` – removes common words (the, and, is, etc.)
  - `max_features=5000` – keeps only top 5000 words
  - `fit_transform()` on training data:
    - Learns vocabulary from training emails
    - Computes IDF weights from training data
    - Transforms training texts to 5000-dim vectors
- If vectorizer provided (for inference):
  - Only transforms using existing vocabulary/IDF
  - This prevents **data leakage** into test set
- **Result:**
  - `tfidf_train`: sparse matrix (2441, 5000)
  - `tfidf_test`: sparse matrix (611, 5000)

```python
    # Convert URL features (dense) to sparse and combine
    url_train_sparse = csr_matrix(url_train.values.astype(float))
    url_test_sparse = csr_matrix(url_test.values.astype(float))

    X_train = hstack([tfidf_train, url_train_sparse])
    X_test = hstack([tfidf_test, url_test_sparse])

    return X_train, X_test, y_train, y_test, vectorizer
```

**Explanation:**

- URL features are dense DataFrames (dense arrays)
- Convert to sparse matrices using `csr_matrix()`:
  - `csr_matrix` = Compressed Sparse Row (memory efficient)
  - Most URL features are 0 anyway (when no URLs)
- `hstack()` horizontally stacks (concatenates columns):
  - 5000 TF-IDF columns + 4 URL columns = **5004 total features**
- **Final shapes:**
  - `X_train`: (2441, 5004) – training data
  - `X_test`: (611, 5004) – test data
  - `y_train`: (2441,) – training labels
  - `y_test`: (611,) – test labels

**Data Flow Diagram:**

```
Original DataFrame (3052 rows, 3 cols)
        │
        ├─→ clean_text() → cleaned_text column
        │
        ├─→ train_test_split() → 80/20 split
        │   ├─→ X_train_text (2441)
        │   ├─→ X_test_text (611)
        │
        ├─→ build_url_features() → 4 URL features
        │   ├─→ url_train (2441, 4)
        │   ├─→ url_test (611, 4)
        │
        ├─→ TfidfVectorizer.fit_transform(train)
        │   ├─→ tfidf_train (2441, 5000)
        │   ├─→ tfidf_test (611, 5000)
        │
        └─→ hstack() → combine
            ├─→ X_train (2441, 5004)
            ├─→ X_test (611, 5004)
```

---

### 5. `model.py` – Model Training & Hyperparameter Tuning

**Purpose:** Train Logistic Regression models and find optimal hyperparameters.

**Code Walkthrough:**

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
import joblib

def train_logistic(X_train, y_train):
    """Baseline Logistic Regression with class balancing."""
    model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model
```

**Explanation:**

- **Logistic Regression** = linear model for binary classification
  - Computes: `probability = 1 / (1 + e^(-w·x - b))`
  - Learns weights `w` and bias `b` from data
- **Parameters:**
  - `class_weight='balanced'` – automatically weights minority class (spam) higher
    - Normal: both classes equal importance
    - Balanced: spam (501 emails) weighted ~5x more than ham (2551 emails)
    - Prevents model from just predicting "ham" all the time
  - `max_iter=1000` – maximum gradient descent iterations
    - Needed for convergence with large sparse matrices
  - `random_state=42` – reproducible results
- `fit()` learns weights from training data
- **Returns:** trained model object

```python
def tune_logistic(X_train, y_train):
    """Hyperparameter tuning using GridSearchCV (5-fold, F1 scoring)."""
    param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
    base = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    grid = GridSearchCV(base, param_grid, cv=5, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)
    print("Best parameters:", grid.best_params_)
    return grid.best_estimator_
```

**Explanation:**

- `C` parameter = inverse of regularization strength
  - `C=0.01` – high regularization (weights stay small, underfitting)
  - `C=1` – default regularization (balanced)
  - `C=100` – low regularization (weights can be large, may overfit)
- **GridSearchCV process:**
  1. Splits training data into 5 folds
  2. For each C value:
     - Trains on 4 folds
     - Validates on 1 fold
     - Repeats 5 times (leaving out each fold once)
     - Computes F1 score
  3. Averages the 5 F1 scores for each C value
  4. Selects C with best average F1
- `scoring='f1'` – uses F1 as metric (balances precision & recall)
- `n_jobs=-1` – uses all CPU cores (parallel)
- **Result:** C=100 typically wins (model can fit more patterns)
- `grid.best_estimator_` – returns model trained on full training set with best C

```python
def save_model(model, vectorizer, model_path='model.joblib', vec_path='vectorizer.joblib'):
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
```

**Explanation:**

- `joblib.dump()` serializes Python objects to disk
- Saves:
  - `model.joblib` – trained LogisticRegression (weights + bias)
  - `vectorizer.joblib` – fitted TfidfVectorizer (vocabulary + IDF)
- No raw data stored – only learned parameters

```python
def load_model(model_path='model.joblib', vec_path='vectorizer.joblib'):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer
```

**Explanation:**

- `joblib.load()` deserializes saved objects from disk
- **Returns:** model and vectorizer ready for predictions
- Used by `api.py` and `test.py` at startup

**Logistic Regression Mathematics:**

For each email, the model computes:

$$
\text{score} = w_1 \cdot x_1 + w_2 \cdot x_2 + \ldots + w_{5004} \cdot x_{5004} + b
$$

Then applies sigmoid:

$$
\text{probability} = \frac{1}{1 + e^{-\text{score}}}
$$

Decision:

- If probability > 0.5 → **spam** (label 1)
- If probability ≤ 0.5 → **ham** (label 0)

**Training:** Logistic Regression uses gradient descent to minimize cross-entropy loss:

$$
\text{Loss} = -\frac{1}{n} \sum_{i=1}^{n} [y_i \log(p_i) + (1-y_i) \log(1-p_i)]
$$

Where:

- $y_i$ = true label (0 or 1)
- $p_i$ = predicted probability
- $n$ = number of training examples

---

### 6. `evaluate.py` – Model Evaluation

**Purpose:** Measure model performance on test set using standard metrics.

**Code Walkthrough:**

```python
from sklearn.metrics import accuracy_score, f1_score, classification_report

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    return acc, f1
```

**Explanation:**

1. **`model.predict(X_test)`** – Get predictions for all test emails
   - Returns array of 0s and 1s (ham/spam)

2. **`accuracy_score(y_test, y_pred)`** – Overall correctness
   - Formula: (correct predictions) / (total predictions)
   - Range: 0 to 1 (higher is better)
   - **Example:** 605 correct out of 611 = 0.9902 accuracy
   - **Limitation:** Doesn't account for class imbalance

3. **`f1_score(y_test, y_pred)`** – Harmonic mean of precision & recall
   - Formula: $F1 = 2 \times \frac{\text{precision} \times \text{recall}}{\text{precision} + \text{recall}}$
   - Balances finding spam (recall) and not false-alarming (precision)
   - Better metric for imbalanced datasets

4. **`classification_report(y_test, y_pred)`** – Detailed per-class metrics
   - Shows precision, recall, f1, support (count) for each class
   - **Example output:**

   ```
                 precision    recall  f1-score   support

              0       0.99      0.99      0.99       511
              1       0.97      0.98      0.98       100

       accuracy                           0.99       611
      macro avg       0.98      0.98      0.98       611
   weighted avg       0.99      0.99      0.99       611
   ```

**Metrics Explained:**

| Metric        | Formula         | Meaning                                        |
| ------------- | --------------- | ---------------------------------------------- |
| **Precision** | TP / (TP + FP)  | Of predicted spam, how many are actually spam? |
| **Recall**    | TP / (TP + FN)  | Of actual spam, how many did we catch?         |
| **F1-Score**  | 2 × (P×R)/(P+R) | Balanced average of precision & recall         |
| **Support**   | Count           | Number of samples in test set                  |

Where:

- **TP (True Positive):** Predicted spam, actually spam ✓
- **FP (False Positive):** Predicted spam, actually ham ✗
- **TN (True Negative):** Predicted ham, actually ham ✓
- **FN (False Negative):** Predicted ham, actually spam ✗

**Typical Results:**

```
Baseline Logistic Regression (C=1.0):
  Accuracy: 0.9853  (603/611 correct)
  F1-Score: 0.9543

Tuned Logistic Regression (C=100):
  Accuracy: 0.9951  (608/611 correct)
  F1-Score: 0.9848  (much better balance)
```

---

### 7. `api.py` – REST API for Predictions

**Purpose:** Serve predictions over HTTP using FastAPI.

**Code Walkthrough:**

```python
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
```

**Explanation:**

- `FastAPI()` creates web application
- Loads frozen model artifacts at startup
- If loading fails, sets both to None (error handling for missing files)
- Using try/except prevents crashes if `.joblib` files missing

```python
def extract_urls(text):
    return re.findall(r'https?://[^\s]+', text)
```

**Explanation:**

- Same URL extraction regex as in `data_loader.py`
- Used during inference on new email text

```python
@app.get('/')
def home():
    return {'message': 'Phishing/Spam Detection API is running'}
```

**Explanation:**

- Route: `GET http://localhost:8000/`
- Returns simple JSON confirming API is alive
- Useful for health checks

```python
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
```

**Explanation:**

- **Route:** `POST http://localhost:8000/predict`
- **Input validation:**
  - Returns 503 if model/vectorizer not loaded
  - Returns 422 if 'text' field missing
- `raw_text` = raw email from user
- `cleaned` = lowercased version

```python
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
```

**Explanation:**

- **Step 1:** Vectorize text using frozen TF-IDF vocabulary
  - `vectorizer.transform([cleaned])` → (1, 5000) sparse matrix
- **Step 2:** Extract URLs from raw text
  - `url_based_features()` → dict with 4 values
  - Convert to DataFrame row, then sparse matrix
- **Step 3:** Combine features
  - `hstack()` → (1, 5004) matrix
- **Step 4:** Predict
  - `model.predict()` → array([0]) or array([1])
  - `[0]` extracts the single prediction value
- **Step 5:** Format output
  - Convert 0→"ham", 1→"spam"
  - Return JSON response

**Example API Call:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "You won! Click http://192.168.1.1/win"}'
```

**Example Response:**

```json
{ "prediction": "spam", "label": 1 }
```

**How to Run:**

```bash
cd src
uvicorn api:app --reload
```

Then open browser at `http://127.0.0.1:8000/docs` for interactive API docs.

---

### 8. `test.py` – Manual Testing Script

**Purpose:** Quick test of saved model on a sample email.

**Code Walkthrough:**

```python
import joblib, re
from scipy.sparse import hstack, csr_matrix
from preprocess import clean_text
from feature_engineering import url_based_features

# Load saved model & vectorizer
model = joblib.load('model.joblib')
vectorizer = joblib.load('vectorizer.joblib')
```

**Explanation:**

- Loads frozen artifacts from disk
- Ready for inference

```python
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
```

**Explanation:**

- **Input:** Sample spam email text
- **Processing:** Same as in `api.py` but with print statements
- **Output:**
  ```
  TF-IDF non-zero features: (sparse matrix representation)
  URL features: {'num_urls': 1, 'contains_ip': 1, 'avg_url_length': 27, 'avg_dots': 3}
  Prediction: [1]  (spam)
  ```

**How to Run:**

```bash
cd src
python test.py
```

---

## Model Artifacts

### `vectorizer.joblib` – The Text Transformer

**What it stores:**

- **Vocabulary:** Dictionary mapping 5000 words to indices (0–4999)
- **IDF values:** 5000 numbers representing inverse document frequency

**How it's created:**

```
1. Read all 2441 training emails
2. Split into words, remove stopwords
3. Count document frequency of each word
4. Select top 5000 most frequent words
5. Compute IDF: log(1 + N / (1 + df)) + 1
6. Save vocabulary + IDF array
```

**How it's used (inference):**

```
1. Take new email text
2. Count occurrences of each 5000 known words (TF)
3. Multiply TF × IDF for each word
4. Return 5000-number vector
```

**Example:**

```
Email: "free free win"
Vocabulary contains: {'free': 0, 'win': 2, ...}

TF counts: [2, 0, 1, 0, ...]  (free=2, win=1, others=0)
IDF values: [1.2, 1.5, 1.3, ...]

TF-IDF: [2.4, 0.0, 1.3, ...]
```

**Size:** ~100–500 KB

**Key fact:** No training data stored, only learned vocabulary.

---

### `model.joblib` – The Spam Detector

**What it stores:**

- **Coefficients (weights):** 5004 numbers (one per feature)
- **Intercept (bias):** Single number

**How it's created:**

```
1. Receive training data: 2441 emails × 5004 features + labels
2. Initialize weights to random values
3. For each iteration:
   - Calculate score = w·x + b for each email
   - Convert to probability via sigmoid
   - Compute error (difference from true label)
   - Update weights to reduce error
4. Repeat until convergence
5. Save learned weights + bias
```

**How it's used (inference):**

```
1. Take 5004-feature vector
2. Calculate: score = w₁×x₁ + w₂×x₂ + ... + w₅₀₀₄×x₅₀₀₄ + b
3. Apply sigmoid: probability = 1 / (1 + e^(-score))
4. Return 0 if probability ≤ 0.5, else 1
```

**Example:**

```
Features: [0.8, 0.7, 0.9, ..., 1, 1, 28.0, 3.0]
Weights:  [2.5, 1.8, 1.2, ..., 1.5, 0.8, -0.2, 0.1]
Bias: -0.3

score = (0.8×2.5) + (0.7×1.8) + ... + (3.0×0.1) + (-0.3)
      = 2.0 + 1.26 + ... + 0.3 + (-0.3)
      = +3.2

probability = 1 / (1 + e^(-3.2)) = 0.96

Since 0.96 > 0.5 → predict SPAM
```

**Size:** ~5–10 KB

**Key fact:** No training data stored, only learned weights.

---

## Pipeline Flow

### During Training (`main.py`)

```
Email Files (3052)
    ↓
[data_loader.py] Load + extract URLs
    ↓ DataFrame (3052 rows)
[preprocess.py] Clean text, split 80/20, TF-IDF + URL features
    ↓
Train Set (2441, 5004)     Test Set (611, 5004)
    ↓
[model.py] Train baseline + GridSearch tuning
    ↓
Best Model (C=100, 98.48% F1)
    ↓
[evaluate.py] Measure test performance
    ↓
Save: model.joblib + vectorizer.joblib
```

### During Inference (API)

```
New Email Text (user input)
    ↓
[api.py] Load vectorizer + model
    ↓
Clean + extract URLs
    ↓
vectorizer.transform() → 5000 TF-IDF
    ↓
url_based_features() → 4 URL features
    ↓
Combine → 5004 features
    ↓
model.predict() → 0 or 1
    ↓
Return JSON: {"prediction": "ham/spam", "label": 0/1}
```

---

## Summary Table

| File                     | Purpose              | Input                | Output                 | Dependencies        |
| ------------------------ | -------------------- | -------------------- | ---------------------- | ------------------- |
| `main.py`                | Orchestrate pipeline | Email files          | Trained models         | All other src files |
| `data_loader.py`         | Load + parse emails  | Raw email files      | DataFrame (text, URLs) | pandas, re          |
| `feature_engineering.py` | Extract URL features | DataFrame            | 4 numerical features   | pandas, re          |
| `preprocess.py`          | Vectorize + split    | DataFrame            | Train/test matrices    | sklearn, scipy      |
| `model.py`               | Train models         | Feature matrices     | Trained model          | sklearn, joblib     |
| `evaluate.py`            | Measure performance  | Predictions + labels | Metrics                | sklearn             |
| `api.py`                 | Serve predictions    | HTTP JSON            | HTTP JSON              | FastAPI, joblib     |
| `test.py`                | Quick inference test | Sample text          | Print results          | joblib, scipy       |
| `vectorizer.joblib`      | Text vectorization   | Email text           | 5000-dim vector        | (frozen)            |
| `model.joblib`           | Classification       | 5004-dim vector      | 0 or 1 prediction      | (frozen)            |

---

## Quick Start

### Step 1: Train Model

```bash
cd src
python main.py
```

Output:

```
Loaded 3052 emails: {0: 2551, 1: 501}
Train shape: (2441, 5004), Test shape: (611, 5004)

=== Baseline Logistic Regression ===
Accuracy: 0.9853
F1-Score: 0.9543

=== Tuning with GridSearchCV ===
Best parameters: {'C': 100}
Accuracy: 0.9951
F1-Score: 0.9848

Best model saved as model.joblib, vectorizer saved as vectorizer.joblib
```

### Step 2: Start API

```bash
cd src
uvicorn api:app --reload
```

Output:

```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete
```

### Step 3: Make Prediction

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Click http://192.168.1.1/win to claim prize!"}'
```

Response:

```json
{ "prediction": "spam", "label": 1 }
```

---

## FAQ

**Q: Why only lowercase for text cleaning?**
A: TF-IDF handles punctuation/case via its built-in tokenization. Too much cleaning loses useful patterns.

**Q: Why stratified split?**
A: Ensures test set has same 83% ham / 17% spam ratio as training. Prevents skewed evaluation.

**Q: Why URL features matter?**
A: Phishers use IPs, multiple URLs, and suspicious domain structures. These patterns are easy to detect numerically.

**Q: Can I replace Logistic Regression with another model?**
A: Yes! The vectorizer is independent. You could use RandomForest, SVM, NeuralNet, etc. on the same features.

**Q: Why save vectorizer and model separately?**
A: Separation of concerns. You can retrain the model with the same vectorizer, or use a different vectorizer with same model structure.

**Q: Is the data leakage-free?**
A: Yes. Vectorizer fitted only on training data. URL features computed identically for all emails. GridSearchCV uses cross-validation within training set only.
