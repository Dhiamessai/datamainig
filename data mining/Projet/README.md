# Projet - No-Code Data Mining & ML Platform (Gradio Version)

A user-friendly web application built with Gradio that allows users to perform end-to-end data science workflows without writing a single line of code.

## Features
- **Data Loading**: Upload CSV or Excel files and preview data.
- **EDA**: Statistical summaries and interactive visualizations (Histograms, Boxplots, Scatter plots, Heatmaps).
- **Preprocessing**: Handle missing values and remove duplicates.
- **Supervised Learning**: 
  - Classification (KNN, SVM, Decision Tree, Random Forest)
  - Regression (Linear Regression, SVR)
- **Unsupervised Learning**: Clustering (K-Means, Hierarchical, DBSCAN).
- **Evaluation**: Automated metrics calculation and visualization (Accuracy, Confusion Matrix, RMSE, Silhouette Score).

## Installation
1. Ensure you have Python 3.8+ installed.
2. Clone this repository or download the files.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run
Navigate to the project root directory and run:
```bash
python app.py
```
The application will be available at `http://127.0.0.1:7860` by default.
