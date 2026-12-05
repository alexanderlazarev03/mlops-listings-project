
# MLOps Listings Project

HSE University | MLOps Course | 2026

## Project Overview

This educational project focuses on developing a reproducible
end-to-end machine learning pipeline for listing price prediction.

The project covers the entire machine learning lifecycle,
including data ingestion, preprocessing, model training,
evaluation, deployment, experiment tracking, automated testing,
continuous integration, and prediction analysis.

## Data Source

The dataset is stored in Yandex Object Storage.

- Bucket: `mlops26-course-bucket`
- Object key: `prepared/listings.csv`
- Endpoint: `https://storage.yandexcloud.net`

Data is retrieved directly from S3 using the boto3 library,
without requiring manual downloads.

## Technology Stack

- Python
- pandas and NumPy
- scikit-learn
- boto3
- Jupyter Notebook
- Docker and Docker Compose
- FastAPI
- MLflow
- pytest
- GitHub Actions
- Streamlit

## S3 Configuration

The following environment variables are required
to access Yandex Object Storage:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`

Credentials are stored locally and must never be
committed to the repository.

## Project Roadmap

### Homework 1: ML Pipeline and Docker

- Repository setup and documentation
- Data ingestion from S3
- Exploratory data analysis
- Model training and evaluation
- Reproducible scikit-learn Pipeline
- Model serialization
- Docker-based batch training
- FastAPI inference service
- Docker Compose orchestration

### Homework 2: Experiment Tracking and CI

- MLflow experiment tracking
- Model and hyperparameter comparison
- Automated testing with pytest
- Continuous integration with GitHub Actions
- Prediction analysis with Streamlit

## Development Workflow

Each project component is developed in a separate
feature branch created from the latest version of main.

All changes are reviewed and integrated into main
through Pull Requests.

## Project Status

Under development.

