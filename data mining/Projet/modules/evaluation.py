import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score, silhouette_score
import numpy as np

def evaluate_classification(y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    metrics_str = f"**Accuracy:** {acc:.4f}"
    
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    return metrics_str, fig

def evaluate_regression(y_test, y_pred):
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    metrics_str = f"**RMSE:** {rmse:.4f}\n**R² Score:** {r2:.4f}"
    return metrics_str, None

def evaluate_clustering(X, labels):
    if len(set(labels)) > 1:
        score = silhouette_score(X, labels)
        return f"**Silhouette Score:** {score:.4f}"
    else:
        return "Cannot calculate Silhouette Score with only 1 cluster."
