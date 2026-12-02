# 📱 Mobile Usage Addiction Prediction

A Machine Learning project that predicts an individual's mobile phone addiction level based on their mobile usage patterns, lifestyle habits, and health-related factors.

The project includes data preprocessing, feature engineering, feature selection, hyperparameter optimization, model evaluation, experiment tracking with MLflow, and an interactive Streamlit application. It is also containerized using Docker for easy deployment.

## 🚀 Project Overview

Excessive mobile phone usage can affect productivity, sleep, and overall well-being. This project uses machine learning regression models to estimate mobile phone addiction levels from user-related data.

**Objective:** Predict the `Addiction_Level` on a scale of 1 to 10.

**Dataset:**
- 6,000 records
- 22 original columns
- 5 engineered features
- Target variable: `Addiction_Level`

## ✨ Key Features

- Data ingestion and preprocessing
- Missing-value and data-quality handling
- Exploratory data analysis and feature engineering
- Feature selection to identify relevant predictors
- Multiple regression algorithms for model comparison
- Hyperparameter tuning using Optuna
- Cross-validation for model evaluation
- Experiment tracking using MLflow
- Interactive prediction interface using Streamlit
- Docker containerization and Docker Compose support

## 🧠 Machine Learning Models

The project evaluates eight regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor
5. Support Vector Regression (SVR)
6. K-Nearest Neighbors (KNN)
7. Ridge Regression
8. Lasso Regression

Optuna is used for hyperparameter optimization of the applicable models.

### Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The previously evaluated Gradient Boosting model achieved:

| Metric | Test Score |
|---|---:|
| MAE | 0.1504 |
| RMSE | 0.3207 |
| R² Score | 0.9601 |

These are results from the held-out test evaluation; performance may vary with different data splits.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Hyperparameter Tuning | Optuna |
| Experiment Tracking | MLflow |
| Model Persistence | Joblib |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Containerization | Docker, Docker Compose |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
Mobile_Usage_Addiction_Prediction/
│
├── data/
│   └── processed/
│       └── cleaned_mobile_addiction_data.csv
│
├── models/
│   └── Gradient_Boosting.joblib
│
├── src/
│   ├── data_ingestion/
│   │   └── data_ingestion.py
│   │
│   ├── data_preprocessing/
│   │   └── data_preprocessing.py
│   │
│   ├── feature_engineering/
│   │   └── feature_engineering.py
│   │
│   ├── model_building/
│   │   └── model_building.py
│   │
│   └── model_evaluation/
│       └── model_evaluation.py
│
├── app.py
├── main.py
├── params.yaml
├── requirements.txt
├── requirements-docker.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── generate_model_report.py
└── test_saved_model.py
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/marishetty-ramyakrishna/Mobile_Usage_Addiction_Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Mobile_Usage_Addiction_Prediction
```

### 3. Create a virtual environment

```bash
python -m venv myenv
```

Activate it on Windows:

```bash
myenv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 🐳 Run Using Docker

Docker allows you to run the application in a container without manually configuring the Python environment.

### 1. Build and start the application

```bash
docker compose up -d --build
```

### 2. Open the application

```text
http://localhost:8502
```

### 3. Stop the application

```bash
docker compose down
```

## 📊 Application Workflow

1. User enters personal and mobile usage information.
2. The application prepares the input data.
3. Feature engineering generates the required derived features.
4. The trained Gradient Boosting pipeline processes the input.
5. The model predicts the addiction level.
6. The prediction is displayed through the Streamlit interface.

## 📈 Experiment Tracking with MLflow

MLflow is used to track model experiments and evaluation information, including:

- Model parameters
- Evaluation metrics
- Model artifacts
- Model size
- Prediction time

This helps organize and compare machine learning experiments.

## 🔮 Future Improvements

- Add model monitoring and data drift detection.
- Improve model generalization through additional validation.
- Implement automated model retraining.
- Add CI/CD workflows for deployment.
- Explore additional features and algorithms.
- Improve prediction explainability using SHAP.

## ⚠️ Disclaimer

This project is intended for educational and machine learning demonstration purposes. Predictions are estimates based on the dataset and should not be considered a medical diagnosis or clinical assessment.

## 👩‍💻 Author

**Marishetty Ramyakrishna**

- GitHub: [marishetty-ramyakrishna](https://github.com/marishetty-ramyakrishna)
- LinkedIn: [Marishetty Ramyakrishna](https://www.linkedin.com/in/marishetty-ramyakrishna/)

---

⭐ If you find this project interesting, consider giving the repository a star!
