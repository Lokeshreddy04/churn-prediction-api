# Churn Prediction API

## Overview

This project deploys a Machine Learning model using FastAPI to predict customer churn.

The API receives customer information through a REST endpoint and returns a prediction indicating whether the customer is likely to churn or remain with the company.

This project demonstrates the complete machine learning deployment workflow:

* Model Training
* Model Persistence using Joblib
* Model Loading
* API Development with FastAPI
* Interactive API Testing with Swagger UI

---

## Dataset

Dataset Used:

IBM Telco Customer Churn Dataset

### Target Variable

Churn

* Yes = Customer Leaves
* No = Customer Stays

### Features

* Gender
* Senior Citizen
* Partner
* Dependents
* Tenure
* Phone Service
* Multiple Lines
* Internet Service
* Online Security
* Online Backup
* Device Protection
* Tech Support
* Streaming TV
* Streaming Movies
* Contract Type
* Paperless Billing
* Payment Method
* Monthly Charges
* Total Charges

---

## Machine Learning Model

Algorithm:

* K-Nearest Neighbors (KNN)

The trained model was saved using Joblib and loaded into the FastAPI application for real-time predictions.

---

## API Endpoint

### POST /predict

Accepts customer information and returns a churn prediction.

### Example Request

{
"gender": "Male",
"SeniorCitizen": 0,
"Partner": "Yes",
"Dependents": "No",
"tenure": 2,
"PhoneService": "Yes",
"MultipleLines": "No",
"InternetService": "Fiber optic",
"OnlineSecurity": "No",
"OnlineBackup": "No",
"DeviceProtection": "No",
"TechSupport": "No",
"StreamingTV": "Yes",
"StreamingMovies": "Yes",
"Contract": "Month-to-month",
"PaperlessBilling": "Yes",
"PaymentMethod": "Electronic check",
"MonthlyCharges": 95.5,
"TotalCharges": 191.0
}

### Example Response

{
"prediction": "Yes"
}

---

## Running the Project

### Install Dependencies

pip install -r requirements.txt

### Start FastAPI Server

uvicorn app:app --reload

### Open Swagger Documentation

http://127.0.0.1:8000/docs

---

## Technologies Used

* Python
* FastAPI
* Scikit-Learn
* Joblib
* Pandas
* Pydantic
* Uvicorn

---

## Project Structure

churn-prediction-api/

├── models/

│   └── telco_churn_KNN_model.joblib

├── app.py

├── README.md

├── requirements.txt

└── .gitignore

---

## Concepts Demonstrated

* Machine Learning Deployment
* FastAPI
* REST APIs
* Model Persistence
* Joblib
* Swagger Documentation
* Real-Time Prediction

---

## Future Improvements

* Docker Deployment
* Cloud Deployment
* Authentication
* Batch Prediction Endpoint
* Monitoring and Logging
