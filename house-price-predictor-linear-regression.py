
import pandas as pd
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


REFERENCE_YEAR = 1405

FEATURES = [
    "area",
    "building_age",
    "floor",
    "rooms",
    "elevator",
    "parking",
    "warehouse",
    "renovation"
]


data = pd.DataFrame({
    "area": [50, 80, 100, 120, 150, 70, 90, 110],
    "construction_year": [1390, 1395, 1400, 1385, 1398, 1392, 1396, 1399],
    "floor": [2, 3, 4, 2, 5, 3, 3, 4],
    "rooms": [1, 2, 3, 3, 4, 2, 2, 3],
    "elevator": [0, 1, 1, 0, 1, 0, 1, 1],
    "parking": [1, 1, 1, 0, 1, 0, 1, 1],
    "warehouse": [0, 1, 1, 1, 1, 0, 0, 1],
    "renovation": [1, 0, 0, 2, 1, 1, 0, 0],
    "price": [500, 800, 1000, 1200, 1500, 650, 900, 1100]
})


if data.isnull().any().any():
    raise ValueError("Dataset contains missing values.")

if (data["area"] <= 0).any():
    raise ValueError("Area must be positive.")

if (data["price"] <= 0).any():
    raise ValueError("Price must be positive.")

binary_columns = ["elevator", "parking", "warehouse"]

for column in binary_columns:
    if not data[column].isin([0, 1]).all():
        raise ValueError(f"Invalid values in {column}.")

if not data["renovation"].isin([0, 1, 2]).all():
    raise ValueError("Renovation must be between 0 and 2.")

if (data["construction_year"] > REFERENCE_YEAR).any():
    raise ValueError("Invalid construction year.")


data["building_age"] = REFERENCE_YEAR - data["construction_year"]

X = data[FEATURES]
y = data["price"]


model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=10.0)
)


cv = LeaveOneOut()

predictions = cross_val_predict(
    model,
    X,
    y,
    cv=cv
)

mae = mean_absolute_error(y, predictions)
rmse = np.sqrt(mean_squared_error(y, predictions))
r2 = r2_score(y, predictions)


print("Model Evaluation")
print("----------------")
print(f"MAE:  {mae:.2f} million units")
print(f"RMSE: {rmse:.2f} million units")
print(f"R2:   {r2:.3f}")


model.fit(X, y)


new_house = {
    "area": 90,
    "construction_year": 1397,
    "floor": 3,
    "rooms": 2,
    "elevator": 1,
    "parking": 1,
    "warehouse": 0,
    "renovation": 0
}


if new_house["area"] <= 0:
    raise ValueError("Area must be positive.")

if not REFERENCE_YEAR >= new_house["construction_year"] >= 1300:
    raise ValueError("Invalid construction year.")

if new_house["floor"] < 1 or new_house["rooms"] < 1:
    raise ValueError("Floor and rooms must be positive.")

for column in binary_columns:
    if new_house[column] not in [0, 1]:
        raise ValueError(f"Invalid value for {column}.")

if new_house["renovation"] not in [0, 1, 2]:
    raise ValueError("Invalid renovation level.")


new_house["building_age"] = (
    REFERENCE_YEAR - new_house["construction_year"]
)

input_data = pd.DataFrame(
    [{key: new_house[key] for key in FEATURES}],
    columns=FEATURES
)

predicted_price = model.predict(input_data)[0]

print("\nPrediction")
print("----------------")
print(f"Predicted price: {predicted_price:.2f} million units")

if predicted_price < 0:
    print("Warning: Model produced an unrealistic negative price.")

print("\nNote: This model is experimental.")
