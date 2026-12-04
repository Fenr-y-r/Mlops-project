import os
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

tracking_uri=os.getenv("MLFLOW_TRACKING_URI","http://mlflow-svc:5000")
model_uri= os.getenv("MODEL_URI","models:/Employee-churn@champion")
state = {"pipeline":None}
@asynccontextmanager
async def lifespan(_app:FastAPI):
    mlflow.set_tracking_uri(tracking_uri)
    state["pipeline"]=mlflow.sklearn.load_model(model_uri) # type: ignore
    yield

app= FastAPI(title="Employee Churn prediciton API",version="1.0.0",lifespan=lifespan)

class CustomerFeatures(BaseModel):
    customer_id: str
    tenure: int = Field(...,ge=0)
    MonthlyCharges: float = Field(...,ge=0)
    TotalCharges: float = Field(...,ge=0)
    Contract: Literal["Month-to-month","One year","Two year"]
    InternetService: Literal["DSL","Fiber optic","No"]
    TechSupport: Literal["Yes","No","No internet service"]
    PaymentMethod: Literal["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]

@app.get("/health")
def health():
    return {"status":"ok","model_uri":model_uri}

@app.post("/predict")
def predict(data:CustomerFeatures):
    row=pd.DataFrame([{"tenure":data.tenure,
                       "MonthlyCharges":data.MonthlyCharges,
                       "TotalCharges":data.TotalCharges,
                       "Contract":data.Contract,
                       "InternetService":data.InternetService,
                       "TechSupport":data.TechSupport,
                       "PaymentMethod":data.PaymentMethod}])
    prob =float(state["pipeline"].predict_proba(row)[0][1]) # type: ignore
    return{
        "customer_id":data.customer_id,
        "churn_probability":round(prob,4),
        "high_risk":prob >=0.65,
    }