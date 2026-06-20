from fastapi import FastAPI
import pandas as pd
import joblib
import pandas as pd


app = FastAPI()

model = joblib.load('telco_churn_KNN_model.joblib')
# print('model loaded successfully')


from pydantic import BaseModel
class Customer(BaseModel):

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])

    prediction = model.predict(data)
    

    return {
        "prediction": prediction[0]
    }

    