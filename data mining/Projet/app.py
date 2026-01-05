import gradio as gr
import pandas as pd
from modules.data_loader import load_data, get_dataset_info
from modules.eda import get_statistics, get_missing_values, get_univariate_plot, get_bivariate_plot, get_correlation_plot
from modules.preprocessing import handle_preprocessing
from modules.supervised import train_supervised_model
from modules.unsupervised import run_unsupervised_clustering

def update_ui_on_load(file):
    df = load_data(file.name)
    if isinstance(df, str):
        return None, df, gr.update(choices=[]), gr.update(choices=[]), gr.update(choices=[])
    
    info = get_dataset_info(df)
    cols = df.columns.tolist()
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    return df, info, gr.update(choices=cols), gr.update(choices=cols), gr.update(choices=num_cols)

def process_eda_univariate(df, col, plot_type):
    return get_univariate_plot(df, col, plot_type)

def process_eda_bivariate(df, x, y):
    return get_bivariate_plot(df, x, y)

def process_preprocessing(df, remove_dup, strategy):
    new_df, msg = handle_preprocessing(df, remove_dup, strategy)
    return new_df, new_df.head(), msg

def process_supervised(df, task, target, features, test_size, algo, k, c_svm, depth, n_est, c_svr):
    params = {'k': k, 'c': c_svm if task == 'Classification' else c_svr, 'depth': depth, 'n_estimators': n_est}
    metrics, fig = train_supervised_model(df, task, target, features, test_size, algo, params)
    return metrics, fig

def process_unsupervised(df, features, algo, n_clusters, eps, min_samples):
    params = {'n_clusters': n_clusters, 'eps': eps, 'min_samples': min_samples}
    metrics, fig = run_unsupervised_clustering(df, features, algo, params)
    return metrics, fig

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 No-Code Data Mining & Machine Learning Platform")
    
    df_state = gr.State()
    
    with gr.Row():
        file_input = gr.File(label="Upload Dataset (CSV/Excel)")
        dataset_info = gr.Markdown("Please upload a dataset to begin.")

    with gr.Tabs():
        with gr.TabItem("1. Data Preview"):
            data_preview = gr.DataFrame()

        with gr.TabItem("2. EDA"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Statistics")
                    stats_output = gr.DataFrame()
                    missing_output = gr.DataFrame()
                with gr.Column():
                    gr.Markdown("### Correlation Heatmap")
                    corr_plot = gr.Plot()
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Univariate Analysis")
                    uni_col = gr.Dropdown(label="Select Column")
                    uni_type = gr.Radio(["Histogram", "Boxplot"], label="Plot Type", value="Histogram")
                    uni_btn = gr.Button("Plot Univariate")
                    uni_plot = gr.Plot()
                with gr.Column():
                    gr.Markdown("### Bivariate Analysis")
                    bi_x = gr.Dropdown(label="X Axis")
                    bi_y = gr.Dropdown(label="Y Axis")
                    bi_btn = gr.Button("Plot Bivariate")
                    bi_plot = gr.Plot()

        with gr.TabItem("3. Preprocessing"):
            remove_dup = gr.Checkbox(label="Remove Duplicates")
            missing_strat = gr.Dropdown(["None", "Drop Rows", "Fill with Mean", "Fill with Median", "Fill with Mode"], label="Handle Missing Values", value="None")
            pre_btn = gr.Button("Apply Preprocessing")
            pre_msg = gr.Markdown()
            pre_preview = gr.DataFrame(label="Cleaned Data Preview")

        with gr.TabItem("4. Supervised Learning"):
            with gr.Row():
                with gr.Column():
                    sup_task = gr.Radio(["Classification", "Regression"], label="Task", value="Classification")
                    sup_target = gr.Dropdown(label="Target Column")
                    sup_features = gr.Dropdown(label="Feature Columns", multiselect=True)
                    sup_split = gr.Slider(0.1, 0.5, value=0.2, label="Test Split Ratio")
                    
                    # Algorithm Selection
                    sup_algo = gr.Dropdown(["KNN", "SVM", "Decision Tree", "Random Forest", "Linear Regression", "SVR"], label="Algorithm")
                    
                    # Hyperparameters
                    with gr.Group():
                        gr.Markdown("#### Hyperparameters")
                        k_val = gr.Number(5, label="k (KNN)", visible=True)
                        c_svm = gr.Number(1.0, label="C (SVM)", visible=True)
                        depth = gr.Number(10, label="max_depth (DT)", visible=True)
                        n_est = gr.Number(100, label="n_estimators (RF)", visible=True)
                        c_svr = gr.Number(1.0, label="C (SVR)", visible=True)
                    
                    sup_btn = gr.Button("Train & Evaluate")
                
                with gr.Column():
                    sup_metrics = gr.Markdown("### Metrics")
                    sup_plot = gr.Plot()

        with gr.TabItem("5. Unsupervised Learning"):
            with gr.Row():
                with gr.Column():
                    unsup_features = gr.Dropdown(label="Select Features", multiselect=True)
                    unsup_algo = gr.Dropdown(["K-Means", "Hierarchical Clustering", "DBSCAN"], label="Algorithm")
                    
                    with gr.Group():
                        gr.Markdown("#### Hyperparameters")
                        n_clust = gr.Slider(2, 10, value=3, step=1, label="Number of Clusters")
                        eps = gr.Number(0.5, label="eps (DBSCAN)")
                        min_samp = gr.Number(5, label="min_samples (DBSCAN)")
                    
                    unsup_btn = gr.Button("Run Clustering")
                
                with gr.Column():
                    unsup_metrics = gr.Markdown("### Metrics")
                    unsup_plot = gr.Plot()

    # Event Handlers
    file_input.change(
        update_ui_on_load, 
        inputs=[file_input], 
        outputs=[df_state, dataset_info, uni_col, bi_x, bi_y]
    ).then(
        lambda df: (df.head() if df is not None else None, get_statistics(df) if df is not None else None, get_missing_values(df) if df is not None else None, get_correlation_plot(df) if df is not None else None),
        inputs=[df_state],
        outputs=[data_preview, stats_output, missing_output, corr_plot]
    ).then(
        lambda df: (gr.update(choices=df.columns.tolist()), gr.update(choices=df.columns.tolist())),
        inputs=[df_state],
        outputs=[sup_target, sup_features]
    ).then(
        lambda df: gr.update(choices=df.select_dtypes(include=['number']).columns.tolist()),
        inputs=[df_state],
        outputs=[unsup_features]
    )

    uni_btn.click(process_eda_univariate, inputs=[df_state, uni_col, uni_type], outputs=uni_plot)
    bi_btn.click(process_eda_bivariate, inputs=[df_state, bi_x, bi_y], outputs=bi_plot)
    
    pre_btn.click(process_preprocessing, inputs=[df_state, remove_dup, missing_strat], outputs=[df_state, pre_preview, pre_msg])
    
    sup_btn.click(
        process_supervised, 
        inputs=[df_state, sup_task, sup_target, sup_features, sup_split, sup_algo, k_val, c_svm, depth, n_est, c_svr], 
        outputs=[sup_metrics, sup_plot]
    )
    
    unsup_btn.click(
        process_unsupervised,
        inputs=[df_state, unsup_features, unsup_algo, n_clust, eps, min_samp],
        outputs=[unsup_metrics, unsup_plot]
    )

if __name__ == "__main__":
    demo.launch()
