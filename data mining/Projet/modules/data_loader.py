import pandas as pd

def load_data(file_path):
    if file_path is not None:
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
            return df
        except Exception as e:
            return str(e)
    return None

def get_dataset_info(df):
    info = f"**Shape:** {df.shape[0]} rows, {df.shape[1]} columns\n\n"
    info += "**Data Types:**\n" + str(df.dtypes)
    return info
