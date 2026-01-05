from utils.visualizations import plot_histogram, plot_scatter, plot_boxplot, plot_correlation_matrix

def get_statistics(df):
    return df.describe()

def get_missing_values(df):
    return df.isnull().sum().to_frame(name="Missing Values")

def get_univariate_plot(df, column, plot_type):
    if plot_type == "Histogram":
        return plot_histogram(df, column)
    else:
        return plot_boxplot(df, column)

def get_bivariate_plot(df, x, y):
    return plot_scatter(df, x, y)

def get_correlation_plot(df):
    return plot_correlation_matrix(df)
