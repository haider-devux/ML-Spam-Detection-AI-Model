from data_loader import load_spamassassin_data
from preprocess import prepare_combined_features
from model import train_logistic, tune_logistic, save_model
from evaluate import evaluate

def main():
    # 1. Load data 
    print("Loading emails...")
    df = load_spamassassin_data('./../data/easy_ham', './../data/spam')

    # 2. Prepare combined features (TF‑IDF + URL features)
    print("Preprocessing and feature extraction...")
    X_train, X_test, y_train, y_test, vectorizer = prepare_combined_features(df)
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # 3. Baseline model
    print("\n=== Baseline Logistic Regression ===")
    model_base = train_logistic(X_train, y_train)
    results_base = evaluate(model_base, X_test, y_test,
                            save_cm_path='baseline_confusion_matrix.png')

    # 4. Tuned model (GridSearch)
    print("\n=== Tuning with GridSearchCV ===")
    best_model = tune_logistic(X_train, y_train)
    results_tuned = evaluate(best_model, X_test, y_test,
                             save_cm_path='tuned_confusion_matrix.png')

    # 5. Save best model and vectorizer
    save_model(best_model, vectorizer)
    print("\nBest model saved as model.joblib, vectorizer saved as vectorizer.joblib")

if __name__ == '__main__':
    main()