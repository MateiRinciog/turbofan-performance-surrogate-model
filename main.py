import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("data/turbofan_surrogate_dataset.csv")

print(f"Dataset shape: {df.shape}")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())

if df.isnull().values.any():
    df = df.dropna()

X = df[["altitude_m", "mach", "bpr", "opr", "tit_k"]]
y = df["tsfc_kg_per_n_h"]

X_train, X_test, y_train, y_test = train_test_split(X , y , test_size= 0.2, random_state= 42)


#Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nLinear Regression")
print("MAE:", mae)
print("R2:", r2)
print("\nLinear Regression coefficients:")

for feature, coef in zip(X.columns, model.coef_):
    print(feature, coef)


#Linear Regression with scaling
scaler = StandardScaler()

scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_scaled = LinearRegression()

model_scaled.fit(X_train_scaled, y_train)

predictions_scaled = model_scaled.predict(X_test_scaled)

mae_scaled = mean_absolute_error(y_test, predictions_scaled)
r2_scaled = r2_score(y_test, predictions_scaled)

print("\nLinear Regression with scaling")
print("MAE:", mae_scaled)
print("R2:", r2_scaled)


#Random Forest 
model_random_forest = RandomForestRegressor(
    n_estimators= 100,
    max_depth= None,
    random_state= 42
)

model_random_forest.fit(X_train, y_train)
predictions_random_forest = model_random_forest.predict(X_test)

mae_random_forest = mean_absolute_error(y_test, predictions_random_forest)
r2_random_forest = r2_score(y_test, predictions_random_forest)

print("\nRandom Forest")
print("MAE:", mae_random_forest)
print("R2:", r2_random_forest)

print("\nFeature importances:")
for feature, importance in zip(X.columns, model_random_forest.feature_importances_):
    print(feature, importance)


#Cross-Validation
depths = [2, 3, 5, 8, 12, None]
mean_maes = []

for depth in depths:
    rf_model = RandomForestRegressor(
        n_estimators= 100,
        max_depth= depth,
        random_state= 42
    )

    scores = cross_val_score(
        rf_model,
        X_train,
        y_train,
        cv= 5,
        scoring="neg_mean_absolute_error"
    )

    mean_mae = -scores.mean()
    mean_maes.append(mean_mae)

    print("Depth:", depth, "CV MAE:", mean_mae)

best_index = mean_maes.index(min(mean_maes))
best_depth = depths[best_index]

print("\nBest depth:", best_depth)


# Optimized Random Forest
best_rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth= best_depth,
    random_state= 42
)

best_rf_model.fit(X_train, y_train)
best_rf_model_predictions = best_rf_model.predict(X_test)

mae_best_rf_model = mean_absolute_error(y_test, best_rf_model_predictions)
r2_best_rf_model = r2_score(y_test, best_rf_model_predictions)

print("\nOptimized Random Forest")
print("MAE:", mae_best_rf_model)
print("R2:", r2_best_rf_model)


# Real vs predicted
plt.scatter(y_test, predictions)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="black"
)
plt.title("Real TSFC vs Predicted TSFC")
plt.xlabel("Real TSFC Values")
plt.ylabel("Predicted TSFC Values")
plt.grid()
plt.tight_layout()
plt.savefig("plots/real_vs_predicted.png")
plt.show()


# Prediction for a new operating point
new_case = pd.DataFrame({
    "altitude_m" : [9000],
    "mach": [0.78],
    "bpr": [8.5],
    "opr": [35],
    "tit_k": [1600]
})

new_prediction = model.predict(new_case)

print("\nNew operating point")
print(f"Predicted TSFC: {new_prediction[0]}")