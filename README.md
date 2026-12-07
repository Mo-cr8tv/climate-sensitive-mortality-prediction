
# Climate-Sensitive Mortality Prediction

## 1. Project Overview

This project uses machine learning to classify whether a recorded death may be climate-sensitive based on demographic, geographic, climatic, and temporal features.

It was developed as an independent Data Science capstone project. The problem framing was adapted from a climate and health dataset description found on Zindi. This project is not an official Zindi competition submission.

## 2. Problem Statement

Climate conditions can influence health outcomes. Understanding the relationship between climate variables and recorded deaths can support further research into climate-sensitive mortality.

The objective of this project is to build a machine learning classification model that predicts whether a recorded death is climate-sensitive.

## 3. Dataset

The dataset contains information about recorded deaths, including:

- Demographic features: age and gender
- Geographic features: zone, location, latitude, and longitude
- Climate features: average, minimum, and maximum temperature, and precipitation
- Temporal feature: date of death

The target variable is `is_climate_sensitive`.

Dataset source: Zindi.

## 4. Methodology

The project followed these stages:

1. Data inspection and preparation
2. Data cleaning and validation
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Data preprocessing
6. Model training and comparison
7. Model evaluation
8. Final model development
9. Streamlit application development

### Feature Engineering

The following features were created:

- `year`
- `month`
- `temperature_range`
- `month_sin`
- `month_cos`

### Preprocessing

- Numerical features were standardised using StandardScaler.
- Categorical features were encoded using OneHotEncoder.
- Unknown categories were handled using `handle_unknown='ignore'`.

## 5. Models Evaluated

Three classification algorithms were compared:

- Logistic Regression
- Random Forest
- Gradient Boosting

Gradient Boosting achieved the best weighted validation score and was selected as the final model.

The validation score combined F1-score (60%) and ROC-AUC (40%).

## 6. Model Results

| Model | F1-score | ROC-AUC | Weighted Score |
|---|---:|---:|---:|
| Logistic Regression | 0.8189 | 0.8159 | 0.8177 |
| Random Forest | 0.8074 | 0.8047 | 0.8063 |
| Gradient Boosting | 0.8218 | 0.8349 | 0.8270 |

## 7. Streamlit Application

The project includes an interactive Streamlit application that accepts demographic, geographic, climatic, and date information and returns a model prediction.

To run the application:

```bash
pip install -r requirements.txt
streamlit run App.py
```

The application uses the saved model and preprocessing artifacts in the `artifacts` folder.

## 8. Project Structure

```text
Climate Risk and Health Prediction/
├── artifacts/
│   ├── climate_model.joblib
│   ├── preprocessor.joblib
│   ├── feature_columns.joblib
│   └── location_options.joblib
├── App.py
├── requirements.txt
├── submission.csv
└── Climate Risk and Health Prediction Capstone.ipynb
```

## 9. Limitations

- The model classifies recorded deaths; it does not predict an individual's risk of dying.
- Model predictions do not establish that climate conditions caused a death.
- The dataset contains recorded deaths rather than population-level mortality denominators.
- Predictions may be affected by dataset coverage, quality, and representativeness.
- The model is an educational capstone prototype and is not a clinical or public-health decision system.

## 10. Conclusion

This project demonstrates an end-to-end machine learning workflow, from data preparation and exploratory analysis to model comparison, prediction, and deployment through Streamlit.

It also highlights how demographic, geographic, climatic, and temporal variables can be explored in a climate-sensitive mortality classification task.
