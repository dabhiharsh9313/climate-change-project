import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# 1. Dataset load
df = pd.read_csv("climate_data.csv")

# 2. Country column remove (text hai)
df = df.drop(columns=["Country"])

# 3. Missing values check
df = df.dropna()

# 4. Features (X) and Target (y)
X = df.drop(columns=["Forest Area (%)"])   # Input
y = df["Forest Area (%)"]                  # Output

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Model create
model = LinearRegression()

# 7. Train model
model.fit(X_train, y_train)

# 8. Accuracy check
score = model.score(X_test, y_test)
print("Model Accuracy:", score)

# 9. Save model
joblib.dump(model, "model.pkl")

print("✅ Model trained and saved successfully!")

