import matplotlib.pyplot as plt
import seaborn as sns

def plot_correlation_matrix(df):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
    plt.tight_layout()
    return fig

def plot_histogram(df, column):
    fig, ax = plt.subplots()
    sns.histplot(df[column], kde=True, ax=ax)
    plt.tight_layout()
    return fig

def plot_scatter(df, x, y):
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x=x, y=y, ax=ax)
    plt.tight_layout()
    return fig

def plot_boxplot(df, column):
    fig, ax = plt.subplots()
    sns.boxplot(x=df[column], ax=ax)
    plt.tight_layout()
    return fig
