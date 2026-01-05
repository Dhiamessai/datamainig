from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from modules.evaluation import evaluate_clustering

def run_unsupervised_clustering(df, features, algo, params):
    if len(features) < 2:
        return "Please select at least 2 numerical features.", None
        
    X = df[features].dropna()
    
    if algo == "K-Means":
        model = KMeans(n_clusters=int(params.get('n_clusters', 3)), n_init=10, random_state=42)
    elif algo == "Hierarchical Clustering":
        model = AgglomerativeClustering(n_clusters=int(params.get('n_clusters', 3)))
    elif algo == "DBSCAN":
        model = DBSCAN(eps=float(params.get('eps', 0.5)), min_samples=int(params.get('min_samples', 5)))
        
    labels = model.fit_predict(X)
    metrics_str = evaluate_clustering(X, labels)
    
    # Visualization
    fig, ax = plt.subplots()
    sns.scatterplot(x=X.iloc[:, 0], y=X.iloc[:, 1], hue=labels, palette='viridis', ax=ax)
    plt.tight_layout()
    
    return metrics_str, fig
