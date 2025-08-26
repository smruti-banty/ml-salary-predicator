import pandas as pd

def load_and_clean_data(filepath):
    df = pd.read_csv(filepath)
    df.dropna()
    return df

if __name__ == "main":
    process_df = load_and_clean_data("../data/raw_data.csv")
    print(process_df.head())
