from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model/salary_model.pkl")

class InputData(BaseModel):
    experience: float

@app.get("/")
def home():
    return {"status": "running"}

@app.post("/predict")
def predict_salary(data: InputData):
    salary = model.predict([[data.experience]])[0]
    return {"predicted_salary": salary}
