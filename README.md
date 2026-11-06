# MedPredict – Clinical Analytics

### Healthcare Cost Prediction & Patient Risk Intelligence Platform

An end-to-end Machine Learning platform for healthcare cost estimation, patient risk stratification, clinical data exploration, and intelligent patient segmentation.

<p align="center">
  **Live Application:** [MedPredict Clinical Analytics](https://healthcare-insurance-cost-prediction-mekvzuvgfimmhccezb5qjp.streamlit.app/)
  <br/>
  **Source Code:** [GitHub Repository](https://github.com/hemu1196/Healthcare-Insurance-Cost-Prediction)
</p>

---

## Overview

**MedPredict Clinical Analytics** is an interactive healthcare intelligence platform that applies Machine Learning and predictive analytics to healthcare insurance data.

The platform analyses patient demographics, lifestyle attributes, medical conditions, and healthcare utilization patterns to generate predictive insights through three major Machine Learning workflows:

- **Healthcare Cost Prediction:** Estimates annual medical expenditure using regression models.
- **Patient Risk Intelligence:** Classifies patients into Low/Medium Risk and High Risk categories.
- **Patient Segmentation:** Identifies groups of patients with similar characteristics using unsupervised learning.

The platform combines data preprocessing, feature engineering, model training, evaluation, visualization, and interactive deployment through a centralized Streamlit dashboard.

## Application Dashboard

MedPredict provides a centralized analytics interface with dedicated modules for healthcare data exploration, predictive modelling, and system monitoring.

### Core Dashboard

The home dashboard provides an overview of the dataset, model capabilities, selected algorithms, and healthcare analytics visualizations.

### Application Modules

| Module | Description |
|---|---|
| Home Dashboard | Centralized overview of dataset statistics, model information, and analytical visualizations. |
| Dataset & EDA | Dataset exploration, descriptive statistics, missing-value analysis, and visualization. |
| Healthcare Cost Prediction | Estimates annual medical costs using trained regression models. |
| Patient Risk Prediction | Classifies patient risk into Low/Medium Risk or High Risk categories. |
| Patient Segmentation | Groups patients using unsupervised clustering algorithms. |
| Model Performance | Compares model performance across regression, classification, and clustering. |
| About Project | Provides platform information, methodologies, and technical details. |
| System & Pipeline Status | Provides access to system and machine learning pipeline information. |

## Key Capabilities

- Interactive healthcare analytics dashboard.
- Annual medical cost estimation.
- Patient risk classification.
- Machine Learning model comparison.
- Unsupervised patient segmentation.
- Exploratory Data Analysis (EDA).
- Automated missing-value handling.
- Categorical encoding and numerical feature scaling.
- Feature engineering and model optimization.
- Model evaluation and performance visualization.
- Saved model inference using Joblib.
- Cloud deployment through Streamlit.

---

## Dataset Overview

**Dataset:** Medical Insurance Cost Prediction Dataset  
**File:** `medical_insurance.csv`

| Attribute | Value |
|---|---:|
| Total Records | 100,000 |
| Total Features | 54 |
| Missing Values | 30,083 |
| Duplicate Records | 0 |
| Regression Target | `annual_medical_cost` |
| Classification Target | `is_high_risk` |

### Feature Categories

**Numerical Features**
- Age
- BMI
- Income
- Annual Premium
- Visits in the Previous Year
- Hospitalizations in the Previous Three Years
- Medication Count
- Systolic Blood Pressure
- Diastolic Blood Pressure

**Categorical Features**
- Sex
- Region
- Urban/Rural
- Education
- Employment Status
- Smoking Status
- Alcohol Frequency
- Insurance Plan Type

**Medical and Lifestyle Indicators**
- Hypertension
- Diabetes
- Asthma
- Kidney Disease
- Liver Disease
- Cancer History

### Prediction Targets

**1. Annual Medical Cost – Regression**

Predicts estimated annual healthcare expenditure using patient-related attributes.

Target: `annual_medical_cost`

**2. Patient Risk – Classification**

Classifies patients into two risk categories.

Target: `is_high_risk`

- `0` – Low/Medium Risk
- `1` – High Risk

---

## Machine Learning Architecture

The platform implements 23 Machine Learning algorithms across three analytical workflows.

### 1. Healthcare Cost Prediction – Regression

**Objective:** Estimate annual medical expenditure using supervised learning.

| No. | Algorithm |
|---|---|
| 1 | Linear Regression |
| 2 | Ridge Regression |
| 3 | Lasso Regression |
| 4 | ElasticNet Regression |
| 5 | Polynomial Regression |
| 6 | Decision Tree Regressor |
| 7 | Random Forest Regressor |
| 8 | Gradient Boosting Regressor |
| 9 | Support Vector Regressor (SVR) |
| 10 | K-Nearest Neighbors Regressor |

**Evaluation Metrics**

- R² Score
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)

The dashboard identifies a Tuned Random Forest model as its top regressor, displaying an R² score of 0.9978.

### 2. Patient Risk Intelligence – Classification

**Objective:** Identify patient risk categories using supervised classification.

| No. | Algorithm |
|---|---|
| 1 | Logistic Regression |
| 2 | K-Nearest Neighbors |
| 3 | Gaussian Naive Bayes |
| 4 | Decision Tree Classifier |
| 5 | Support Vector Machine |
| 6 | Random Forest Classifier |
| 7 | AdaBoost Classifier |
| 8 | Gradient Boosting Classifier |
| 9 | Bagging Classifier |
| 10 | Multi-Layer Perceptron |

**Evaluation Metrics**

- Accuracy
- Precision
- Recall
- Weighted F1 Score
- ROC-AUC

The dashboard highlights Gradient Boosting as its top classifier, displaying a Weighted F1 Score of 0.9940.

### 3. Patient Segmentation – Clustering

**Objective:** Discover groups of patients with similar characteristics without using predefined target labels during clustering.

| No. | Algorithm | Approach |
|---|---|---|
| 1 | K-Means | Centroid-Based |
| 2 | Agglomerative Hierarchical Clustering | Bottom-Up |
| 3 | Bisecting K-Means | Top-Down |

**Clustering Evaluation Metrics**

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index

**Visualization Techniques**

- Elbow Method
- Silhouette Analysis
- Hierarchical Dendrogram
- Principal Component Analysis (PCA)
- t-SNE Visualization
- Cluster Distribution
- Cluster Profile Heatmaps

---

## Data Processing & Feature Engineering

The platform incorporates a structured data preparation pipeline.

### Data Cleaning
- Dataset inspection and validation.
- Missing-value identification.
- Duplicate record analysis.
- Numerical and categorical data preprocessing.

### Missing-Value Imputation
- Median imputation for numerical features.
- Most-frequent-value imputation for categorical features.

The dataset contains 30,083 missing values in `alcohol_freq`. Missing values are handled through categorical imputation rather than assuming that missing entries indicate non-consumption.

### Feature Encoding
Categorical attributes are transformed into numerical representations using One-Hot Encoding.

### Feature Scaling
StandardScaler is applied to numerical features where required, particularly for distance-based and margin-based algorithms.

### Feature Engineering

Seven additional features are constructed:

| Feature | Purpose |
|---|---|
| `BMI_Category` | BMI-based patient categorization |
| `Age_Group` | Age-based grouping |
| `Lifestyle_Risk_Score` | Combines selected lifestyle indicators |
| `Hospital_Utilization_Score` | Represents healthcare utilization |
| `Insurance_Coverage_Ratio` | Represents premium and deductible relationships |
| `Total_Chronic_Diseases` | Counts selected chronic disease indicators |
| `Claim_Severity_Index` | Combines selected patient and healthcare-related factors |

### Data Leakage Prevention

- Target variables and patient identifiers are excluded from predictors.
- Preprocessing is fitted using training data.
- Training and testing datasets are separated.
- Potential indirect relationships between features and prediction targets require further validation.

---

## Model Evaluation & Performance

Model performance is assessed using appropriate evaluation metrics for each Machine Learning workflow.

### Dashboard Performance Highlights

| Workflow | Selected Model | Dashboard Metric |
|---|---|---:|
| Regression | Tuned Random Forest | R² = 0.9978 |
| Classification | Gradient Boosting | Weighted F1 = 0.9940 |
| Clustering | K-Means | Silhouette = 0.125 |

**Experimental Note:** The dashboard-displayed Random Forest result and the separately recorded regression notebook result (Lasso R² = 0.1998) are different. They should not be treated as directly comparable until the evaluation dataset, target transformation, preprocessing pipeline, and train/test split are verified. The displayed dashboard metrics are experimental results, not independently validated clinical performance.

### Recorded Regression Experiment

| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| Lasso Regression | 0.1998 | 2667.94 | 1692.05 |

### Recorded Classification Experiment

| Model | Accuracy | Weighted F1 | ROC-AUC |
|---|---:|---:|---:|
| Gradient Boosting | 0.9940 | 0.9940 | 0.9999 |

Classification results require further validation for possible indirect target leakage and dataset-specific relationships.

### Recorded Clustering Experiment

| Algorithm | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|
| K-Means | 0.125 | 3.281 | 104.35 |
| Agglomerative | 0.052 | 3.690 | 76.45 |
| Divisive | 0.121 | 3.295 | 104.43 |

K-Means achieved the highest Silhouette Score in the recorded experiment. However, the relatively low scores indicate limited cluster separation.

---

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine Learning implementation |
| SciPy | Hierarchical clustering |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| PCA | Dimensionality reduction |
| t-SNE | High-dimensional data visualization |
| Jupyter Notebook | Model development and experimentation |
| Streamlit | Interactive web application |
| Joblib | Model serialization and loading |
| Git & GitHub | Version control and source code management |
| Streamlit Cloud | Application deployment |

---

## Project Structure

```text
Healthcare-Insurance-Cost-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── medical_insurance.csv
│
├── notebooks/
│   ├── regression.ipynb
│   ├── classification.ipynb
│   └── clustering.ipynb
│
├── models/
│   └── Saved Machine Learning Models
│
├── results/
│   └── Model Comparison Tables
│
├── requirements.txt
│
└── README.md
```

---

## Installation & Setup

### Prerequisites

- Python 3.9 or later
- pip package manager
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/hemu1196/Healthcare-Insurance-Cost-Prediction.git

cd Healthcare-Insurance-Cost-Prediction
```

### 2. Create a Virtual Environment

**macOS / Linux**

```bash
python3 -m venv venv

source venv/bin/activate
```

**Windows**

```bash
python -m venv venv

venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Launch the Streamlit Application

```bash
streamlit run app/app.py
```

The application will be accessible at:

```text
http://localhost:8501
```

### 5. Run the Machine Learning Notebooks

```bash
jupyter notebook
```

Open the notebooks:

```text
notebooks/regression.ipynb
notebooks/classification.ipynb
notebooks/clustering.ipynb
```

Execute the notebook cells in sequence to reproduce the corresponding experiments and visualizations.

---

## Application Workflow

The platform follows a structured prediction workflow:

1. User accesses the MedPredict dashboard.
2. Patient-related information is entered through the relevant prediction module.
3. Input data is processed using the saved preprocessing pipeline.
4. The selected trained Machine Learning model generates a prediction.
5. Results are presented through the interactive application.
6. Analytical visualizations and model performance information support further exploration.

Joblib is used to persist trained models and load them for inference without retraining during every prediction request.

---

## Project Limitations

- Regression and classification experiments use sampled subsets of the original dataset.
- Clustering experiments use 1,200 sampled records.
- Regression performance depends on the quality and predictive strength of the available features.
- Classification performance requires additional independent validation.
- Clustering results show relatively weak separation between patient groups.
- Dataset-derived predictions do not establish clinical validity or diagnostic accuracy.

## Future Roadmap

Potential enhancements include:

- Independent dataset validation.
- Improved feature selection and model generalization.
- Further investigation of data leakage.
- Advanced ensemble and predictive modelling techniques.
- Improved patient segmentation and interpretability.
- Enhanced dashboard analytics and reporting.
- Expanded model monitoring and pipeline diagnostics.
- Additional visualization and user experience improvements.

---

## Author

**Hema Chandra**

Machine Learning | Python | Predictive Analytics | Healthcare Technology | Data Science

GitHub: [@hemu1196](https://github.com/hemu1196)

Project Repository: [Healthcare Insurance Cost Prediction](https://github.com/hemu1196/Healthcare-Insurance-Cost-Prediction)

---

## References & Documentation

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## Disclaimer

MedPredict Clinical Analytics is an experimental Machine Learning and healthcare analytics platform developed for predictive modelling and educational demonstration.

Its predictions and risk classifications are based on the available dataset and trained models. They are not medical diagnoses, clinical recommendations, or substitutes for professional healthcare assessment.

**MedPredict – Clinical Analytics**

*Transforming Healthcare Data into Predictive Intelligence.*
