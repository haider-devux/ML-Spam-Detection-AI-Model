from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def evaluate(model, X_test, y_test, save_cm_path=None):
    """
    Evaluate model on test data.

    Args:
        model: trained classifier with predict method
        X_test: test features
        y_test: true labels
        save_cm_path: if provided, saves confusion matrix plot to this path

    Returns:
        dict with keys:
            'accuracy', 'f1', 'precision_per_class', 'recall_per_class',
            'confusion_matrix', 'classification_report_str'
    """
    y_pred = model.predict(X_test)

    # Core metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)

    # Per-class precision/recall from classification_report
    report_dict = classification_report(y_test, y_pred, target_names=['ham', 'spam'], output_dict=True)
    precision_ham = report_dict['ham']['precision']
    recall_ham   = report_dict['ham']['recall']
    precision_spam = report_dict['spam']['precision']
    recall_spam   = report_dict['spam']['recall']

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Print to console
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Precision (spam): {prec:.4f}")
    print(f"Recall (spam):    {rec:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=['ham', 'spam']))
    print("Confusion Matrix:")
    print(cm)

    # Save a nice confusion matrix plot if path given
    if save_cm_path:
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['ham', 'spam'],
                    yticklabels=['ham', 'spam'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(save_cm_path, dpi=150)
        plt.close()
        print(f"Confusion matrix plot saved to {save_cm_path}")

    # Return structured dict for documentation
    return {
        'accuracy': acc,
        'f1': f1,
        'precision_spam': prec,
        'recall_spam': rec,
        'precision_per_class': (precision_ham, precision_spam),
        'recall_per_class': (recall_ham, recall_spam),
        'confusion_matrix': cm.tolist(),
        'classification_report_str': classification_report(y_test, y_pred, target_names=['ham', 'spam'])
    }