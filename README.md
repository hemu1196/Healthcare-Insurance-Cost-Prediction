# MedPredict — Healthcare Insurance Cost Prediction & Risk Analytics

An end-to-end machine learning project comparing regression, classification, and clustering models on a 100,000-record medical insurance dataset, served through a multi-page Streamlit dashboard.

**Links:** [Source Code](https://github.com/hemu1196/Healthcare-Insurance-Cost-Prediction) · [Streamlit URL *(verify public/wake status)*](https://healthcare-insurance-cost-prediction-mekvzuvgfimmhccezb5qjp.streamlit.app/)

---

## Overview

MedPredict explores three applied ML tasks on `data/medical_insurance.csv` (100,000 records, 54 raw columns): estimating annual medical cost (`annual_medical_cost`), classifying high-risk patients (`is_high_risk`), and clustering patient cohorts. Preprocessing, training, evaluation, and serialized inference artifacts (`models/*.joblib`) are paired with an interactive Streamlit dashboard for EDA and prediction.

## Implemented Features

- **Data Exploration & EDA:** Descriptive statistics, missing-value inspection (30,083 missing values noted), and distributions.
- **Cost Prediction (Regression):** Trained pipeline saved in `models/best_regressor.joblib`.
- **Risk Stratification (Classification):** Binary risk prediction saved in `models/best_classifier.joblib`.
- **Patient Segmentation (Clustering):** Unsupervised cohort clustering saved in `models/best_clustering.joblib`.
- **Interactive Streamlit Modules:** Home dashboard, dataset/EDA, cost prediction, risk prediction, clustering, model comparison, project overview, and pipeline status.

## Recorded Model Artifacts (`models/model_metadata.json`)

| Task | Saved Pipeline | Recorded Metrics (`random_state=42`) |
|---|---|---|
| Regression (`annual_medical_cost`) | Random Forest Regressor Pipeline | `R² = 0.9978`, `RMSE = 147.62`, `MAE = 7.17` |
| Classification (`is_high_risk`) | Decision Tree Classifier Pipeline | `Accuracy = 0.9980`, `Weighted F1 = 0.9981`, `ROC-AUC = 0.9997` |
| Clustering | K-Means Clustering Pipeline (`k=4`) | `Silhouette = 0.1420`, `Davies-Bouldin = 2.1840`, `Calinski-Harabasz = 485.62` |

> **Important Analytical Note:** The regression R² (`0.9978`) and classification accuracy (`0.9980`) are unusually high for real-world healthcare data. Verify feature definitions and target construction (potential target leakage or deterministic feature derivation) before interpreting these as generalizable real-world predictive performance. The low clustering silhouette score (`0.1420`) indicates substantial overlap between the four K-Means cohorts.

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language & Notebooks | Python, Jupyter Notebook | EDA, preprocessing, model experiments |
| ML & Serialization | scikit-learn, Joblib | Pipelines, evaluation, saved model inference |
| Dashboard | Streamlit | Interactive web UI for EDA and predictions |

## Screenshot

![MedPredict Streamlit dashboard](docs/screenshots/insurance-live.png)
*Captured from the Streamlit dashboard interface.*

## Getting Started

```bash
git clone https://github.com/hemu1196/Healthcare-Insurance-Cost-Prediction.git
cd Healthcare-Insurance-Cost-Prediction
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

*Note: This repository is ~74.5 MB because `data/medical_insurance.csv` (~21 MB) and both `notebooks/` and `notebooks_backup/` are tracked in Git.*

## Known Limitations

- **Streamlit URL status:** As of the December 2026 audit, the hosted Streamlit Community Cloud URL returned HTTP `303` redirecting to Streamlit login (sleeping or restricted access).
- **No automated tests or CI workflow** are currently present.
- **Duplicate folder:** `notebooks_backup/` mirrors `notebooks/` and increases clone size.
- **Educational use only:** Predictions are based on a static tabular dataset and are not clinical advice.

## Roadmap (Planned)

- Audit feature selection and cross-validation for any target leakage in `regression.ipynb` and `classification.ipynb`.
- Remove redundant `notebooks_backup/` and document external dataset download or Git LFS if needed.
- Add automated smoke tests verifying Joblib model loading and Streamlit module imports.

## Contributors

- **Hemachandra Pinjala** ([@hemu1196](https://github.com/hemu1196))
- **snype17** (contributor recorded in repository git history)

## License

No license file is currently included in this repository. All rights remain reserved by the authors unless a license is explicitly added.
