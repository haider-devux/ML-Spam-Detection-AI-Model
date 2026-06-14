from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
import joblib

def train_logistic(X_train, y_train):
    """Baseline Logistic Regression with class balancing."""
    model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model

def tune_logistic(X_train, y_train):
    """Hyperparameter tuning using GridSearchCV (5-fold, F1 scoring)."""
    param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
    base = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    grid = GridSearchCV(base, param_grid, cv=5, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)
    print("Best parameters:", grid.best_params_)
    return grid.best_estimator_

def save_model(model, vectorizer, model_path='model.joblib', vec_path='vectorizer.joblib'):
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)

def load_model(model_path='model.joblib', vec_path='vectorizer.joblib'):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer