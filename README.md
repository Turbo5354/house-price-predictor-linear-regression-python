# 🏠 House Price Predictor

An experimental machine learning project that predicts house prices based on property features using Python and Scikit-learn.

## 📋 Overview

House Price Predictor is a Python-based machine learning project that estimates property prices using features such as area, building age, floor number, rooms, and available amenities.

The project uses **Ridge Regression** with feature scaling to reduce overfitting and improve model stability.

It also includes data validation and model evaluation using cross-validation.

## ✨ Features

The model considers the following features:

- **Area** (m²) - Size of the property
- **Building Age** - Age of the building, calculated from its construction year
- **Floor** - Floor number of the unit
- **Rooms** - Number of rooms
- **Elevator** - Availability of an elevator (0/1)
- **Parking** - Availability of parking (0/1)
- **Warehouse** - Availability of storage (0/1)
- **Renovation** - Renovation level (0 = none, 1 = partial, 2 = full)

## 🧠 Machine Learning

The project uses the following techniques:

- **Ridge Regression** - A regularized linear regression algorithm.
- **StandardScaler** - Standardizes input features before training.
- **Pipeline** - Combines preprocessing and model training.
- **Leave-One-Out Cross Validation** - Evaluates the model using individual samples as validation data.

## 📊 Model Evaluation

The model uses three evaluation metrics:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² | Coefficient of Determination |

These metrics help measure prediction errors and evaluate model performance.

## 🚀 Getting Started

### Prerequisites

- Python 3.6+
- pip

### Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/house-price-predictor.git
cd house-price-predictor
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn
```

### Run

```bash
python3 main.py
```

## 📁 Project Structure

```text
house-price-predictor/
├── main.py
└── README.md
```

## ⚠️ Limitations

- The current dataset contains only 8 samples.
- The dataset is intended for educational purposes.
- Predictions are experimental and should not be used for real estate pricing decisions.
- Model evaluation results may vary significantly due to the small dataset.
- Ridge Regression does not guarantee accurate predictions.

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Scikit-learn

## 📄 License

No license specified.
