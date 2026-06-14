# GuardianAI — ML Spam & Phishing Detection

A production-oriented machine learning project that classifies emails as **legitimate (ham)** or **spam/phishing** using text and URL-based features. The trained model achieves roughly **99.5% accuracy** and **98.5% F1-score** on the Apache SpamAssassin corpus.

This README highlights the key tools, libraries, and infrastructure used across the full ML lifecycle: data processing, training, model persistence, serving, containerization, and cloud deployment.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [ML Pipeline](#ml-pipeline)
- [Key Tools in Detail](#key-tools-in-detail)
  - [scikit-learn](#scikit-learn)
  - [Joblib (Model Serialization)](#joblib-model-serialization)
  - [MLflow (Recommended Extension)](#mlflow-recommended-extension)
  - [Flask & Gunicorn](#flask--gunicorn)
  - [FastAPI](#fastapi)
  - [Docker](#docker)
  - [AWS ECR & Elastic Beanstalk](#aws-ecr--elastic-beanstalk)
- [Quick Start](#quick-start)
- [Deployment Guide](#deployment-guide)
- [API Reference](#api-reference)
- [Model Performance](#model-performance)
- [Further Reading](#further-reading)

---

## Project Overview

| Aspect | Details |
|--------|---------|
| **Problem** | Binary email classification (ham vs. spam/phishing) |
| **Dataset** | [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/) |
| **Samples** | ~3,052 emails (2,551 ham, 501 spam) |
| **Algorithm** | Logistic Regression with `GridSearchCV` hyperparameter tuning |
| **Features** | TF-IDF text vectors (5,000 terms) + 4 URL-based numeric features |
| **App Name** | GuardianAI — real-time email threat analysis |

---

## Technology Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3.12 |
| **ML / Data** | scikit-learn, pandas, scipy, joblib |
| **Visualization** | matplotlib, seaborn |
| **Web (UI)** | Flask, Jinja2 templates, Tailwind CSS |
| **Web (API)** | FastAPI, Uvicorn |
| **Production Server** | Gunicorn (WSGI) |
| **Containerization** | Docker |
| **Cloud** | AWS ECR, AWS Elastic Beanstalk |
| **Experiment Tracking** | *Not yet integrated — see [MLflow section](#mlflow-recommended-extension)* |

---

## Project Structure

```
ML-Spam-Detection-AI-Model/
├── README.md                          # This file
└── code/
    ├── DOCUMENTATION.md               # In-depth code walkthrough
    ├── data/
    │   ├── easy_ham/                  # 2,551 legitimate emails
    │   └── spam/                      # 501 spam emails
    └── src/
        ├── main.py                    # Training pipeline entry point
        ├── data_loader.py             # Load emails & extract URLs
        ├── preprocess.py              # Text cleaning, TF-IDF, train/test split
        ├── feature_engineering.py     # URL-based feature extraction
        ├── model.py                   # Train, tune, save/load model
        ├── evaluate.py                # Metrics & confusion matrix plots
        ├── api.py                     # FastAPI REST service
        ├── app.py                     # Flask web UI (GuardianAI)
        ├── test.py                    # Quick local inference test
        ├── templates/index.html       # GuardianAI frontend
        ├── static/style.css           # Custom styles
        ├── Dockerfile                 # Container image definition
        ├── Dockerrun.aws.json         # AWS Elastic Beanstalk config
        ├── requirements.txt           # Python dependencies
        ├── model.joblib               # Trained classifier (generated)
        └── vectorizer.joblib          # Fitted TF-IDF vectorizer (generated)
```

---

## ML Pipeline

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Email Files    │────▶│  data_loader.py  │────▶│  DataFrame      │
│  (ham + spam)   │     │  text + URLs     │     │  3,052 rows     │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                        ┌──────────────────┐              │
                        │  preprocess.py   │◀─────────────┘
                        │  TF-IDF + URLs   │
                        │  80/20 split     │
                        └────────┬─────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
        ┌───────────┐    ┌─────────────┐   ┌─────────────┐
        │ Baseline  │    │ GridSearch  │   │ evaluate.py │
        │ Logistic  │    │ CV tuning   │   │ metrics +   │
        │ Regression│    │ (C param)   │   │ confusion   │
        └───────────┘    └──────┬──────┘   │ matrix PNG  │
                                │          └─────────────┘
                                ▼
                        ┌───────────────┐
                        │  joblib.dump  │
                        │ model.joblib  │
                        │ vectorizer.   │
                        │ joblib        │
                        └───────┬───────┘
                                │
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
        ┌───────────┐                     ┌───────────┐
        │  app.py   │                     │  api.py   │
        │  Flask UI │                     │  FastAPI  │
        └───────────┘                     └───────────┘
```

**Run the full training pipeline:**

```bash
cd code/src
pip install -r requirements.txt
python main.py
```

---

## Key Tools in Detail

### scikit-learn

The core ML framework for this project.

| Component | Usage in Project |
|-----------|------------------|
| `TfidfVectorizer` | Converts email text into 5,000-dimensional sparse vectors |
| `LogisticRegression` | Binary classifier with `class_weight='balanced'` for imbalanced data |
| `GridSearchCV` | 5-fold cross-validation over `C ∈ {0.01, 0.1, 1, 10, 100}`, scored by F1 |
| `train_test_split` | Stratified 80/20 split (`random_state=42`) |
| Metrics | `accuracy_score`, `f1_score`, `precision_score`, `recall_score`, `confusion_matrix` |

**Feature vector (5,004 dimensions):**

- 5,000 TF-IDF text features
- 4 URL features: `num_urls`, `contains_ip`, `avg_url_length`, `avg_dots`

---

### Joblib (Model Serialization)

[Joblib](https://joblib.readthedocs.io/) is used to persist trained artifacts to disk. It is optimized for large NumPy arrays and scikit-learn objects.

**Saved artifacts:**

| File | Contents |
|------|----------|
| `model.joblib` | Trained `LogisticRegression` (weights + intercept) |
| `vectorizer.joblib` | Fitted `TfidfVectorizer` (vocabulary + IDF values) |

**Training (`model.py`):**

```python
import joblib

joblib.dump(model, 'model.joblib')
joblib.dump(vectorizer, 'vectorizer.joblib')
```

**Inference (`app.py`, `api.py`, `test.py`):**

```python
model = joblib.load('model.joblib')
vectorizer = joblib.load('vectorizer.joblib')
```

Joblib keeps inference simple: load two files at startup and serve predictions without retraining.

---

### MLflow (Recommended Extension)

> **Note:** MLflow is **not currently integrated** in this codebase. The project uses Joblib for direct model serialization. MLflow is listed here because it is a natural fit for the next stage of MLOps maturity.

[MLflow](https://mlflow.org/) would enhance this project by providing:

| Capability | How It Would Apply Here |
|------------|-------------------------|
| **Experiment Tracking** | Log baseline vs. tuned runs, hyperparameters (`C`), and metrics (accuracy, F1) |
| **Model Registry** | Version and promote `model.joblib` artifacts across dev/staging/prod |
| **Reproducibility** | Track Python version, scikit-learn version, and dataset hash per run |
| **Artifact Storage** | Store confusion matrix PNGs and vectorizers alongside model versions |

**Example integration sketch (not in repo):**

```python
import mlflow
import mlflow.sklearn

with mlflow.start_run():
    mlflow.log_param("C", grid.best_params_['C'])
    mlflow.log_metric("f1", results['f1'])
    mlflow.log_metric("accuracy", results['accuracy'])
    mlflow.sklearn.log_model(best_model, "spam-classifier")
    mlflow.log_artifact("tuned_confusion_matrix.png")
```

To add MLflow: `pip install mlflow` and wrap the training block in `main.py` with `mlflow.start_run()`.

---

### Flask & Gunicorn

**Flask** powers the **GuardianAI** web interface (`app.py`):

- Serves `templates/index.html` with a Tailwind CSS UI
- `POST /predict` accepts JSON `{"text": "..."}` and returns label + confidence
- Loads `model.joblib` and `vectorizer.joblib` at startup

**Gunicorn** is the production WSGI server used inside Docker:

```dockerfile
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

- `-w 4` — four worker processes for concurrent requests
- `-b 0.0.0.0:5000` — bind to all interfaces on port 5000

**Local development (Flask dev server):**

```bash
cd code/src
python app.py
# Open http://localhost:5000
```

---

### FastAPI

**FastAPI** (`api.py`) provides a lightweight REST API alternative to the Flask UI.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/predict` | POST | Classify email text |

**Run locally:**

```bash
cd code/src
pip install fastapi uvicorn
uvicorn api:app --reload
# Interactive docs: http://127.0.0.1:8000/docs
```

FastAPI auto-generates OpenAPI/Swagger documentation and is well-suited for programmatic integrations.

---

### Docker

The `Dockerfile` containerizes the Flask application for consistent deployment.

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

**Build and run locally:**

```bash
cd code/src

# Ensure model artifacts exist (run training first)
python main.py

# Build image
docker build -t guardian-ai-app .

# Run container
docker run -p 5000:5000 guardian-ai-app
```

The image bundles the app code, templates, static assets, and `.joblib` model files.

---

### AWS ECR & Elastic Beanstalk

The project is configured for cloud deployment on **AWS**:

| Service | Role |
|---------|------|
| **Amazon ECR** | Private Docker registry for the `guardian-ai-app` image |
| **AWS Elastic Beanstalk** | Runs the containerized app with load balancing and scaling |

**`Dockerrun.aws.json`** tells Elastic Beanstalk which image to pull:

```json
{
  "AWSEBDockerrunVersion": "1",
  "Image": {
    "Name": "164868606624.dkr.ecr.us-east-1.amazonaws.com/guardian-ai-app:latest",
    "Update": "true"
  },
  "Ports": [
    {
      "ContainerPort": 5000,
      "HostPort": 80
    }
  ]
}
```

**Typical deployment workflow:**

```bash
# 1. Authenticate Docker to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin \
  164868606624.dkr.ecr.us-east-1.amazonaws.com

# 2. Build and tag image
docker build -t guardian-ai-app .
docker tag guardian-ai-app:latest \
  164868606624.dkr.ecr.us-east-1.amazonaws.com/guardian-ai-app:latest

# 3. Push to ECR
docker push 164868606624.dkr.ecr.us-east-1.amazonaws.com/guardian-ai-app:latest

# 4. Deploy via Elastic Beanstalk (EB CLI or AWS Console)
eb deploy
```

Container port **5000** is mapped to host port **80** for public HTTP access.

---

## Quick Start

### Prerequisites

- Python 3.12+
- pip
- (Optional) Docker & AWS CLI for deployment

### 1. Install dependencies

```bash
cd code/src
pip install -r requirements.txt
```

For evaluation plots, also install:

```bash
pip install matplotlib seaborn
```

For FastAPI:

```bash
pip install fastapi uvicorn
```

### 2. Train the model

```bash
python main.py
```

Expected output:

```
Loaded 3052 emails: {0: 2551, 1: 501}
Train shape: (2441, 5004), Test shape: (611, 5004)

=== Baseline Logistic Regression ===
Accuracy: ~0.985
F1-Score: ~0.954

=== Tuning with GridSearchCV ===
Best parameters: {'C': 100}
Accuracy: ~0.995
F1-Score: ~0.985

Best model saved as model.joblib, vectorizer saved as vectorizer.joblib
```

### 3. Test inference

```bash
python test.py
```

### 4. Launch the web app

**GuardianAI UI (Flask):**

```bash
python app.py
```

**REST API (FastAPI):**

```bash
uvicorn api:app --reload
```

---

## Deployment Guide

| Step | Action |
|------|--------|
| 1 | Train model and verify `model.joblib` + `vectorizer.joblib` exist in `code/src/` |
| 2 | Build Docker image from `code/src/Dockerfile` |
| 3 | Push image to AWS ECR |
| 4 | Deploy with Elastic Beanstalk using `Dockerrun.aws.json` |
| 5 | Verify health at the Beanstalk environment URL |

---

## API Reference

### Flask (`app.py`) — port 5000

**POST `/predict`**

Request:

```json
{
  "text": "You won! Click http://192.168.1.1/win to claim your prize."
}
```

Response:

```json
{
  "prediction": "Spam/Phishing",
  "is_spam": 1,
  "confidence": "96.42%"
}
```

### FastAPI (`api.py`) — port 8000

**POST `/predict`**

Request:

```json
{
  "text": "Meeting scheduled for 3 PM tomorrow."
}
```

Response:

```json
{
  "prediction": "ham",
  "label": 0
}
```

---

## Model Performance

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Baseline Logistic Regression (`C=1`) | ~98.5% | ~95.4% |
| Tuned Logistic Regression (`C=100`) | ~99.5% | ~98.5% |

Evaluation uses a stratified 20% hold-out test set. Confusion matrix plots are saved as `baseline_confusion_matrix.png` and `tuned_confusion_matrix.png` when running `main.py`.

**URL features that drive spam detection:**

| Feature | Spam Signal |
|---------|-------------|
| `num_urls` | Spam emails often contain multiple links |
| `contains_ip` | Phishers frequently use raw IP addresses in URLs |
| `avg_url_length` | Unusually short or long URLs can be suspicious |
| `avg_dots` | Many subdomains (e.g. `login.secure.bank.fake.com`) indicate phishing |

---

## Further Reading

- **[code/DOCUMENTATION.md](code/DOCUMENTATION.md)** — Line-by-line code documentation for every source file
- **[Apache SpamAssassin Corpus](https://spamassassin.apache.org/old/publiccorpus/)** — Dataset source
- **[scikit-learn Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)** — Algorithm reference
- **[Joblib persistence](https://joblib.readthedocs.io/en/latest/persistence.html)** — Model serialization
- **[MLflow Documentation](https://mlflow.org/docs/latest/index.html)** — Experiment tracking (recommended next step)
- **[AWS ECR User Guide](https://docs.aws.amazon.com/AmazonECR/latest/userguide/)** — Container registry
- **[AWS Elastic Beanstalk Docker](https://docs.aws.amazon.com/elasticbeanstalk/latest/dg/single-container-docker.html)** — Single-container deployment

---

## License & Data

Email data is from the Apache SpamAssassin Public Corpus. Review the corpus license before redistributing data files.

---

## 👨‍💻 Authors

### Asma Haider

- **Email:** [asma.devux@gmail.com](mailto:asma.devux@gmail.com)
- **GitHub:** [@haider-devux](https://github.com/haider-devux)

### Uzair Abdullah

- **Email:** [uzairabdullah272004@gmail.com](mailto:uzairabdullah272004@gmail.com)
- **GitHub:** [@uzairabdullah272004-svg](https://github.com/uzairabdullah272004-svg)

---

## 📞 Support

For questions, issues, or suggestions:

- Open an issue on GitHub
- **Email:** [uzairabdullah272004@gmail.com](mailto:uzairabdullah272004@gmail.com)
- **Email:** [bsse23051@itu.edu.pk](mailto:bsse23051@itu.edu.pk)
