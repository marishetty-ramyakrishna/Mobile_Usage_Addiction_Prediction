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

The project evaluates eight regression
