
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


## Batch Prediction

The trained model can be used for batch price prediction
without running Jupyter Notebook.

### Prerequisites

- Python 3.14.2
- Docker
- Input dataset: `data/listings.csv`
- Trained model: `models/model.joblib`

The dataset and model must be prepared using the notebooks
before running batch prediction.

### Local execution

```bash
pip install -r requirements.txt
python src/predict.py
```

### Docker execution

Build the Docker image:

```bash
docker build -t mlops-listings-batch:1.0 .
```

Run batch prediction:

```bash
mkdir -p outputs

docker run --rm \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/outputs:/app/outputs" \
  mlops-listings-batch:1.0
```

### Results

- Generated 20,151 predictions.
- Validated local and Docker predictions.
- Confirmed numerical consistency between environments.
- Saved prediction results in CSV format.


## REST API

The project provides a FastAPI service for individual
Airbnb price predictions.

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Service information |
| GET | /health | Health check |
| POST | /predict | Price prediction |
| GET | /docs | Swagger documentation |

### Local API Execution

```bash
pip install -r requirements.txt
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Swagger documentation is available at:

http://localhost:8000/docs

## Docker Compose

The project includes two services:

- API: REST API for individual predictions.
- Batch: batch prediction for CSV datasets.

### Start API

```bash
docker compose up -d --build api
```

### Health Check

```bash
curl http://localhost:8000/health
```

### Run Batch Prediction

```bash
docker compose run --rm --build batch
```

Batch prediction results are saved to:

`outputs/predictions_compose.csv`

### Stop Services

```bash
docker compose down
```

### Validation Results

- Successfully deployed FastAPI inside Docker.
- Validated API endpoints and input data validation.
- Configured API and batch services using Docker Compose.
- Generated 20,151 batch predictions in each environment.
- Verified prediction consistency across environments.

The trained model and input dataset must be prepared
before starting the services. They are mounted into
containers through external directories.


## MLflow Experiment Tracking

MLflow is used to track model hyperparameters,
evaluation metrics and trained models.

### Experiment Results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Random Forest Log | 70.43 | 371.01 | 0.3729 |
| Random Forest | 78.70 | 320.95 | 0.5307 |
| Linear Regression | 116.83 | 439.94 | 0.1183 |
| Dummy Regressor | 145.33 | 474.30 | -0.0248 |

Random Forest Log was selected based on the lowest MAE.

### Run MLflow UI

```bash
mlflow ui \
  --backend-store-uri sqlite:///mlflow_tracking/mlflow.db \
  --host 0.0.0.0 \
  --port 5000
```

Experiments are stored locally using SQLite.

Experiment tracking notebook:

`03_mlflow_tracking.ipynb`

Evaluation results:

`reports/mlflow_metrics.csv`


## Automated Testing

The project uses Pytest for automated testing of
machine learning models, batch prediction and REST API.

### Install Development Dependencies

```bash
pip install -r requirements-dev.txt
```

### Run All Tests

```bash
python -m pytest tests/ -v
```

### Test Coverage

| Component | Number of tests |
|---|---:|
| Model | 7 |
| Batch Prediction | 4 |
| FastAPI | 7 |
| Production Model Integration | 4 |
| Total | 22 |

Tests cover:

- Model loading and prediction.
- Missing value handling.
- Unknown categorical values.
- Prediction reproducibility.
- Batch CSV processing.
- API endpoint functionality.
- Input data validation.
- Prediction consistency.

Synthetic data and a temporary model are used to make
automated tests independent of the original dataset.

Production model integration tests are automatically
skipped if the trained model file is unavailable.


## Continuous Integration

The project uses GitHub Actions for automated continuous
integration.

The CI workflow runs on every push to main and feature
branches, as well as pull requests targeting main.

### CI Pipeline

The pipeline consists of two jobs:

**Python Automated Tests**

- Set up Python 3.14.2.
- Install project dependencies.
- Check dependency compatibility.
- Validate Python syntax.
- Run automated tests using Pytest.

**Docker Build Validation**

- Build the batch prediction Docker image.
- Build the FastAPI Docker image.
- Validate Docker Compose configuration.

The workflow uses Ubuntu 24.04 to ensure compatibility
with Python 3.14.2.

Workflow configuration:

`.github/workflows/ci.yml`

## Streamlit Web Application

The project provides an interactive web application
for Airbnb rental price prediction.

The application communicates with the FastAPI service
and supports all ten model input features.

### Features

- Interactive property characteristics input.
- API availability monitoring.
- Real-time price prediction.
- Model evaluation metrics.
- Input validation and error handling.

### Run the Application

Make sure the trained model is available at:

`models/model.joblib`

Start FastAPI and Streamlit using Docker Compose:

```bash
docker compose up -d --build api streamlit
```

### Service Endpoints

| Service | URL |
|---|---|
| Streamlit | http://localhost:8501 |
| FastAPI | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

### Batch Prediction

```bash
docker compose run --rm --build batch
```

### Stop Services

```bash
docker compose down
```

The Streamlit application uses the internal Docker
network to communicate with FastAPI.

All three Docker images are validated automatically
by the GitHub Actions CI pipeline.




## Project Architecture

```mermaid
flowchart TD
    S3[Yandex Object Storage] --> DATA[Local Dataset]
    DATA --> EDA[Data Analysis and Preprocessing]
    EDA --> TRAIN[Model Training]
    TRAIN --> MLFLOW[MLflow Experiment Tracking]
    TRAIN --> MODEL[Random Forest Log]

    MODEL --> BATCH[Batch Prediction]
    MODEL --> API[FastAPI]

    BATCH --> CSV[Predictions CSV]

    USER[User] --> UI[Streamlit]
    UI --> API
    API --> UI

    GIT[GitHub Repository] --> CI[GitHub Actions]
    CI --> TESTS[Pytest]
    CI --> DOCKER[Docker Build Validation]
```



## Project Reproducibility

### 1. Clone the Repository

```bash
git clone https://github.com/alexanderlazarev03/mlops-listings-project.git
cd mlops-listings-project
```

### 2. Install Dependencies

Python version: 3.14.2.

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-ui.txt
```

### 3. Prepare Data and Train Models

Execute the notebooks in the following order:

1. `01_read_data.ipynb`
2. `02_model_training.ipynb`
3. `03_mlflow_tracking.ipynb`

Access to the original S3 bucket requires authorized
credentials.

The dataset and trained model must be available locally
before starting the prediction services.

### 4. Run Automated Tests

```bash
python -m pytest tests/ -v
```

### 5. Start the Application

```bash
docker compose up -d --build api streamlit
```

### 6. Run Batch Prediction

```bash
docker compose run --rm --build batch
```

### 7. Stop the Application

```bash
docker compose down
```

## Project Limitations

- Access to the original dataset requires S3 credentials.
- The trained model and MLflow artifacts are stored locally.
- Production model integration tests require the model file.
- The final model was selected using the temporal test split.
- Further evaluation on independent future data is recommended.
- GitHub Actions provides continuous integration,
  but automated deployment is not configured.



  ## Final Results

- Original dataset: 20,151 observations.
- Dataset after duplicate removal: 19,191 observations.
- Training dataset: 12,570 observations.
- Test dataset: 6,621 observations.
- Input features: 10.
- Evaluated models: 4.
- Selected model: Random Forest Log.
- Test MAE: 70.43.
- Test RMSE: 371.01.
- Test R2: 0.3729.
- MAE improvement over baseline: 51.54%.
- Automated tests: 22.
- Docker images: 3.
- Experiment tracking: MLflow.
- Continuous integration: GitHub Actions.
- REST API: FastAPI.
- Web application: Streamlit.




## Quick Start

### Prerequisites

- Docker
- Docker Compose v2.30 or later
- Authorized access to Yandex Object Storage
- Python 3.14.2 for local development

### 1. Clone the Repository

```bash
git clone https://github.com/alexanderlazarev03/mlops-listings-project.git
cd mlops-listings-project
```

### 2. Configure S3 Access

```bash
cp .env.example .env
```

Provide valid S3 credentials in the local `.env` file.

Required environment variables:

| Variable | Description |
|---|---|
| AWS_ACCESS_KEY_ID | S3 access key ID |
| AWS_SECRET_ACCESS_KEY | S3 secret access key |
| AWS_DEFAULT_REGION | ru-central1 |
| S3_ENDPOINT_URL | https://storage.yandexcloud.net |
| S3_BUCKET | mlops26-course-bucket |
| S3_KEY | prepared/listings.csv |

Credentials are excluded from Git and Docker build contexts.

### 3. Start the Complete ML Pipeline

```bash
docker compose up --build
```

No manual dataset download or pretrained model is required.

Docker Compose automatically:

1. Starts the training container.
2. Downloads the dataset directly from S3.
3. Removes duplicates and splits the dataset.
4. Trains the sklearn Pipeline.
5. Evaluates the model.
6. Saves model.pkl to the shared Docker volume.
7. Completes the training container with exit code 0.
8. Starts FastAPI after successful training.
9. Starts Streamlit after the API becomes healthy.

### 4. Available Services

| Service | Address |
|---|---|
| FastAPI | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |
| Streamlit | http://localhost:8501 |

### 5. Example Prediction Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 4,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

### 6. Shared Model Volume

The train and api services share the model_storage
Docker volume.

The training service creates:

- model.pkl
- training_metrics.json

The API loads the trained Pipeline from the shared
volume without additional training.

The model is serialized using Python pickle.

### 7. Automated Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

The project contains 28 automated tests.

Tests that require the original local Joblib model
are skipped when the corresponding artifact is absent.

### 8. Batch Prediction

Run the data loading notebook to create the local
data/listings.csv file before batch inference.

After successful training, run:

```bash
docker compose run --rm --build --no-deps batch
```

Predictions are saved to:

`outputs/predictions_compose.csv`

### 9. Stop Services

```bash
docker compose down
```

The shared model volume is preserved.


## Project Architecture

```mermaid
flowchart TD
    S3[Yandex Object Storage] --> TRAIN[Docker Train]
    ENV[Environment Variables] --> TRAIN
    TRAIN --> PREP[ColumnTransformer]
    PREP --> RF[Random Forest Log]
    RF --> VOL[Shared Volume - model.pkl]
    RF --> METRICS[Training Metrics]

    VOL --> API[FastAPI]
    VOL --> BATCH[Batch Prediction]

    BATCH --> CSV[Predictions CSV]

    USER[User] --> UI[Streamlit]
    UI --> API
    API --> UI

    NOTEBOOK[Jupyter Notebooks] --> MLFLOW[MLflow]
    S3 --> NOTEBOOK

    GIT[GitHub] --> CI[GitHub Actions]
    CI --> TESTS[28 Pytest Tests]
    CI --> IMAGES[4 Docker Images]
```



## MLflow Hyperparameter Optimization

MLflow is used for local experiment tracking with a SQLite backend.

The research is implemented in `03_mlflow_tracking.ipynb`.

### Experiments

1. Comparison of four machine learning models.
2. Hyperparameter tuning of five Random Forest Log configurations.
3. Final evaluation of baseline and optimized configurations.

### Temporal Data Split

| Dataset | Period | Observations |
|---|---|---:|
| Training | March 2026 | 5724 |
| Validation | June 2026 | 6846 |
| Test | September 2026 | 6621 |

Hyperparameters are selected using the validation dataset.
Final models are trained on the combined training and validation data.

### Final Test Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| MAE | 70.575340 | 62.825552 |
| RMSE | 374.050517 | 324.656610 |
| R2 | 0.362610 | 0.519832 |

The optimized model reduced test MAE by 10.98% and RMSE by 13.21%.

### Reproducibility

- Hyperparameters and evaluation metrics are logged in MLflow.
- Trained pipelines are stored as model artifacts.
- Model restoration and prediction consistency are validated.
- An external MLflow server is not required.
- The notebook uses the S3 configuration described above.

### Experiment Reports

- `reports/mlflow_tuning_metrics.csv`
- `reports/mlflow_final_metrics.csv`
- `reports/mlflow_model_comparison.csv`

The original Homework 1 production model remains unchanged.


## Automated Testing

The project contains 35 automated tests implemented with pytest.

### Test Coverage

| Component | Number of tests |
|---|---:|
| Data loading | 4 |
| Training and Pipeline | 9 |
| Model inference | 7 |
| FastAPI | 7 |
| Batch prediction | 4 |
| Integration | 4 |
| Total | 35 |

### Run Tests

Install development dependencies:

    python -m pip install -r requirements-dev.txt

Run the test suite:

    python -m pytest tests/ -v

### Testing Approach

- Mock-based S3 data loading.
- Temporal data splitting and duplicate removal.
- Pipeline preprocessing and missing value handling.
- Unknown categorical feature handling.
- Model serialization and prediction consistency.
- FastAPI endpoint validation using TestClient.
- Batch prediction validation.

Core tests do not require real S3 credentials, running Docker
containers, or a pretrained production model.

Optional integration tests are skipped when the production
model is unavailable.



## Continuous Integration

The project uses two independent GitHub Actions workflows.

### Python Tests

Workflow: `.github/workflows/tests.yml`

- Automatically triggered on push and pull requests.
- Configures Python 3.14.2.
- Installs project and testing dependencies.
- Validates Python syntax and dependency compatibility.
- Executes the pytest test suite.

The Python testing workflow does not require Docker,
S3 credentials, an MLflow server, or a pretrained model.

Optional production model integration tests are skipped
when the model artifact is unavailable.

### Docker Validation

Workflow: `.github/workflows/ci.yml`

- Builds the training Docker image.
- Builds the batch inference Docker image.
- Builds the FastAPI Docker image.
- Builds the Streamlit Docker image.
- Validates the Docker Compose configuration.

Docker validation is independent of the Python testing workflow.



## Streamlit Prediction Analytics

The project includes an independent Streamlit application
for analyzing inference results.

Application: `app.py`

### Installation

    python -m pip install -r requirements-ui.txt

### Run the application

    streamlit run app.py

The analytics application does not require a running FastAPI
service, Docker containers, or an MLflow server.

### Input Data Format

Upload one or two CSV files containing:

- `predicted_price` - required prediction column.
- `actual_price` - optional target column.

The application supports both model comparison and
temporal dataset comparison.

### Generate Monitoring Datasets

Configure the S3 environment variables as described above.

Install the main project dependencies:

    python -m pip install -r requirements.txt

Generate prediction datasets:

    python -m src.prepare_monitoring_data

The script trains a fixed Random Forest Log pipeline
on March 2026 data and generates predictions for:

- `outputs/june_predictions.csv`
- `outputs/september_predictions.csv`

Upload June as the baseline dataset and September
as the new dataset.

### Analytics Features

- Number of observations.
- Descriptive statistics and quantiles.
- Normalized prediction histograms.
- Boxplot comparison.
- Empirical cumulative distribution functions.
- Population Stability Index (PSI).
- Kolmogorov-Smirnov statistic.
- MAE, RMSE and R2 when actual prices are available.
- Mean prediction error.
- CSV export of descriptive statistics.

### Model Comparison Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| MAE | 70.5753 | 62.8256 |
| RMSE | 374.0505 | 324.6566 |
| R2 | 0.3626 | 0.5198 |

The optimized model reduced MAE by 10.98%.

### Temporal Dataset Comparison

| Metric | June | September |
|---|---:|---:|
| Observations | 6846 | 6621 |
| Mean prediction | 208.3090 | 208.2817 |
| MAE | 86.7275 | 79.5344 |
| RMSE | 393.0284 | 416.3877 |
| R2 | 0.2509 | 0.2102 |

Prediction distributions remained similar across periods,
while model quality metrics demonstrated mixed dynamics.

Generated prediction files are stored locally and are
not committed to the public repository.

## Statistical Model Comparison (Extra Assignment)

The statistical analysis compares the baseline and
optimized Random Forest Log models on the same
test dataset of 6,621 observations.

Notebook: `04_statistical_analysis.ipynb`

### Research Methods

- Paired t-test.
- Paired bootstrap with 10,000 iterations.
- 95% confidence interval for MAE improvement.
- Binomial sign test.
- Paired permutation test.
- Price segment analysis.
- Sensitivity analysis for expensive observations.

### Main Results

| Metric | Baseline | Optimized |
|---|---:|---:|
| MAE | 70.5753 | 62.8256 |
| RMSE | 374.0505 | 324.6566 |
| R2 | 0.3626 | 0.5198 |

- MAE reduction: 10.98%.
- RMSE reduction: 13.21%.
- Improved predictions: 64.69%.
- Mean absolute error improvement: 7.7498.
- 95% bootstrap confidence interval: [6.2378, 9.8291].
- Paired t-test p-value: 3.15e-17.
- MAE improvement across all six price segments.
- MAE reduction after excluding the most expensive
  10% of observations: 9.80%.

The results support the statistical significance
and robustness of the observed model improvement
under the stated assumptions.

### Reproduce the Analysis

1. Configure S3 credentials as described above.
2. Run `03_mlflow_tracking.ipynb` to generate
   `outputs/model_predictions_comparison.csv`.
3. Run all cells in `04_statistical_analysis.ipynb`.

### Reports

- `reports/statistical_summary.csv`
- `reports/statistical_segment_metrics.csv`
- `reports/statistical_sensitivity.csv`
- `reports/statistical_effect_summary.csv`
- `reports/statistical_bootstrap.csv`

### Limitations

The analysis evaluates fixed trained models and assumes
independence between observations.

The September dataset was previously used for model
evaluation. Further validation on an unseen future
period is recommended.

The original production model remains unchanged.