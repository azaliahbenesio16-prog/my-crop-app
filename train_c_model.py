import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("CAgri.csv")
df.columns = df.columns.str.strip()

# =========================
# CLEAN DATA FIRST
# =========================
df["FertilizerUsed"] = df["FertilizerUsed"].replace({
    "Chemical Fertilizer": "Chemical",
    "Organic Compost": "Organic",
    "Complete Fertilizer": "Chemical",
    "Urea": "Chemical"
})

df["PesticideType"] = df["PesticideType"].replace({
    "Herbicede": "Herbicide"
})

# =========================
# COLUMNS
# =========================
cat_cols = [
    "CropType",
    "SeedType",
    "FertilizerUsed",
    "PesticideType",
    "Irrigation"
]

encoders = {}

# =========================
# ENCODE FEATURES (AFTER CLEANING)
# =========================
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# =========================
# ENCODE TARGET
# =========================
target_encoder = LabelEncoder()
df["Yield_Category"] = target_encoder.fit_transform(df["Yield_Category"])
encoders["target"] = target_encoder

# =========================
# FEATURES / TARGET
# =========================
X = df.drop("Yield_Category", axis=1)
y = df["Yield_Category"]

# =========================
# TRAIN MODEL
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# =========================
# SAVE
# =========================
joblib.dump(model, "classification_model.pkl")
joblib.dump(encoders, "classification_encoders.pkl")

print("✅ Classification model fixed and saved!")