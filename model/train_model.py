from etl.process_data import load_and_clean_data
from sklearn.linear_model import LinearRegression
import joblib

def train_and_save_model():
    df = load_and_clean_data("../data/raw_data.csv")
    x = df[["experience"]]
    y = df["salary"]

    model = LinearRegression()
    model.fit(x, y)

    joblib.dump(model, "../model/salary_model.pkl")
    print("✅ Model trained and saved.")

if __name__ == "__main__":
    train_and_save_model()
