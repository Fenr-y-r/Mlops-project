import joblib
import pandas as pd
import numpy as np
import argparse
import os
import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from dotenv import load_dotenv
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = ["Contract","InternetService", "TechSupport", "PaymentMethod"]
load_dotenv()

Base_dir=Path(__file__).resolve().parent
Data_path = Base_dir / "data" / "dataset.csv"
Model_name=os.getenv("MODEL_NAME", "Employee-churn")
def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int,default=150)
    parser.add_argument("--max-depth", type=int,default=8)
    parser.add_argument("--experiment",type=str,default=os.getenv("MLFLOW_EXPERIMENT", "telco-churn-rf"))
    parser.add_argument("--promote",action="store_true")
    return parser.parse_args()

def main():
    args=parse_args()
    tracking_uri=os.getenv("MLFLOW_TRACKING_URI","http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)
    df = pd.read_csv(Data_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"],errors="coerce").fillna(0.0)
    
    X=df[NUMERIC_COLS + CATEGORICAL_COLS]
    Y=(df["Churn"] == "Yes").astype(int)
    x_train, x_test, y_train, y_test = train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
    
    preprocessor= ColumnTransformer(transformers=[("num",StandardScaler(),NUMERIC_COLS),("cat",OneHotEncoder(handle_unknown="ignore"),CATEGORICAL_COLS)])
    pipeline = Pipeline(
        steps=[
                    ("preprocessor",preprocessor),
                    ("classifier",RandomForestClassifier(
                        n_estimators=args.n_estimators,
                        max_depth=args.max_depth,
                        class_weight="balanced",
                        random_state=42
                        )
            )
            ]
    )
    
    with mlflow.start_run(run_name=f"rf-n{args.n_estimators}-d{args.max_depth}"):
        pipeline.fit(x_train,y_train)
        
        probs = pipeline.predict_proba(x_test)[:,1]
        preds = (probs >=0.5).astype(int)
        
        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test,probs)),4),
            "f1_score": round(float(f1_score(y_test,preds)),4),
            "precision": round(float(precision_score(y_test,preds)),4),
            "recall": round(float(recall_score(y_test,preds)),4)
        }
        mlflow.log_params(
            {
                "model_type": "RandomForestClassifier",
                "n_estimator": args.n_estimators,
                "max_depth": args.max_depth,
                "class_weight": "balanced",
                "num_features": len(NUMERIC_COLS) + len(CATEGORICAL_COLS)
            }
        )
        mlflow.log_metrics(metrics)
        signature = infer_signature(x_train,pipeline.predict_proba(x_train))
        model_info =mlflow.sklearn.log_model( # type: ignore
            sk_model = pipeline,
            name="model",
            signature=signature,
            input_example=x_train.head(2),
            registered_model_name=Model_name,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
            )
        print(f"logged version: {model_info.registered_model_version} | Metrics : {metrics}")
        
        if args.promote:
            client=MlflowClient()
            client.set_registered_model_alias(name=Model_name,alias="champion",version=str(model_info.registered_model_version))
            print(f"Promoted {Model_name} v{model_info.registered_model_version} to champion")

if __name__ == "__main__":
    main()
            