import pandas as pd
from sklearn.datasets import fetch_california_housing
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

print("🚀 Fetching the California Housing dataset...")
california = fetch_california_housing()

df = pd.DataFrame(data=california.data, columns=california.feature_names)
df["MedHouseVal"] = california.target

df.to_csv("california_housing.csv", index=False)
print("✅ Success! 'california_housing.csv' has been created.")