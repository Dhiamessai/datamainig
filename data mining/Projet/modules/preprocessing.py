def handle_preprocessing(df, remove_duplicates, missing_strategy):
    status = []
    if remove_duplicates:
        initial_len = len(df)
        df = df.drop_duplicates()
        status.append(f"Removed {initial_len - len(df)} duplicates.")
        
    if missing_strategy != "None":
        if missing_strategy == "Drop Rows":
            df = df.dropna()
        elif missing_strategy == "Fill with Mean":
            df = df.fillna(df.mean(numeric_only=True))
        elif missing_strategy == "Fill with Median":
            df = df.fillna(df.median(numeric_only=True))
        elif missing_strategy == "Fill with Mode":
            for col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0])
        status.append(f"Handled missing values using {missing_strategy}.")
        
    return df, "\n".join(status) if status else "No changes applied."
