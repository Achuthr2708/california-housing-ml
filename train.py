import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

print("====================================")
print("🚀 UPGRADED TURBO ENGINE IS RUNNING!")
print("====================================")

print("📬 Loading california_housing.csv...")
df = pd.read_csv("california_housing.csv")

X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("📊 Data split successfully!")

print("\n⚖️ Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("🤖 Training the Advanced Gradient Boosting model...")
model = HistGradientBoostingRegressor(random_state=42)
model.fit(X_train_scaled, y_train)
print("✅ Training complete!")

print("\n📝 Testing the model on unseen data...")
predictions = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n--- PERFORMANCE METRICS ---")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared Score (Accuracy): {r2:.4f}")

print("\n--- SAMPLE PREDICTIONS ---")
comparison_df = pd.DataFrame({"Actual Price": y_test.values, "Predicted Price": predictions})
comparison_df["Actual Price"] = comparison_df["Actual Price"].apply(lambda x: f"${x*100000:,.2f}")
comparison_df["Predicted Price"] = comparison_df["Predicted Price"].apply(lambda x: f"${x*100000:,.2f}")
print(comparison_df.head())