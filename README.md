# Telco Customer Churn MLOps Platform

End-to-end MLOps pipeline for real-time customer churn scoring and automated alerting on **Amazon EKS Auto Mode**, decoupling model training (**MLflow**) from serving (**FastAPI**) and workflow orchestration (**n8n**).

## Architecture

```text
                        ┌───────────────────────── Amazon EKS (mlops-demo) ─────────────────────────┐
                        │                                                                           │
  Client / CRM ──HTTP──▶│  AWS NLB ──▶ n8n-svc:80 ──▶ n8n Pod ◀──▶ EBS (gp3 PVC)                    │
                        │                                │                                          │
                        │                     http://churn-api-svc:8000/predict                     │
                        │                                │ (Internal ClusterIP)                     │
                        │                                ▼                                          │
                        │                        churn-api (2 Replicas)                             │
                        │                                │                                          │
                        │                     models:/telco-churn@champion                          │
                        │                                ▼                                          │
  Training Jobs (K8s) ──┼── log metrics/models ──▶ mlflow-svc:5000 ──▶ MLflow Pod ◀──▶ EBS (gp3 PVC)│
                        │                                                                           │
                        └───────────────────────────────────────────────────────────────────────────┘
```

## Features

Durability: crashed pods are auto restarted


Elasticialy: resources can be configured to automatically provision in case of increased demand


![n8n workflow](img/image-1.png)

![Inferencing data through an n8n workflow](img/image.png)



```

## Baseline Experiment Results

| Run | F1 | Precision | Recall | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| `rf-n100-d5` | `0.62` | `0.512` | `0.786` | `0.84` |
| `rf-n200-d8` (`@champion`) | `0.628` | `0.528` | `0.773` | `0.839` |
