# Customer Churn Prediction & Retention Intelligence

An end-to-end, production-ready Machine Learning application for predicting customer churn, scoring bulk customer lists, and generating actionable retention recommendations.

## Project Structure

```text
churn_deployment/
├── app.py                  # Interactive Streamlit Web Dashboard
├── api.py                  # FastAPI REST API microservice
├── train.py                # Automated ML training, model selection & pipeline export
├── requirements.txt        # Pinned Python dependencies
├── Dockerfile              # Production container configuration
├── .streamlit/
│   └── config.toml         # Clean UI theme settings
├── data/
│   └── churn.csv           # Your dataset (auto-generates sample data if omitted)
└── models/
    ├── churn_pipeline.joblib  # Serialized preprocessing + champion model
    └── metadata.json          # Model metrics, feature importances & UI schema
```

## Key Upgrades Over Basic Scripts
1. **End-to-End `scikit-learn` Pipeline:** Combines `SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, and the classifier into a single `.joblib` artifact so unseen categories in production never crash the app.
2. **Multi-Model Benchmarking:** Automatically trains and compares **Logistic Regression**, **Random Forest**, and **Gradient Boosting**, saving the champion model by ROC-AUC score.
3. **Interactive Web App (`app.py`):**
   - Single-customer churn risk gauge + adjustable decision threshold
   - Prescriptive retention playbook recommendations based on risk tier
   - Bulk CSV upload & downloadable scored predictions
   - Live retraining directly from the sidebar
4. **REST API (`api.py`):** Ready-to-use `/predict` and `/predict-batch` endpoints with automatic Swagger docs at `/docs`.

## Quick Start (Local)

```bash
pip install -r requirements.txt
# Optional: place your own churn.csv inside data/churn.csv
python train.py
streamlit run app.py
```

## Deploy Now (Free & Fast Options)

### Option A: Streamlit Community Cloud (Easiest — 2 Minutes)
1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, set **Main file path** to `app.py`, and click **Deploy**.

### Option B: Docker / Render / Railway / AWS
```bash
docker build -t customer-churn-app .
docker run -p 8501:8501 customer-churn-app
```


### Link to use this 
https://customer-churn-prediction-oh3.streamlit.app/
