import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("agritrack.csv")

# -------------------------
# CREATE SEPARATE ENCODERS
# -------------------------
crop_enc = LabelEncoder()
seed_enc = LabelEncoder()
fert_enc = LabelEncoder()
pest_enc = LabelEncoder()
irr_enc = LabelEncoder()

df['CropType'] = crop_enc.fit_transform(df['CropType'])
df['SeedType'] = seed_enc.fit_transform(df['SeedType'])
df['FertilizerUsed'] = fert_enc.fit_transform(df['FertilizerUsed'])
df['PesticideType'] = pest_enc.fit_transform(df['PesticideType'])
df['Irrigation'] = irr_enc.fit_transform(df['Irrigation'])

# Save encoders
encoders = {
    "crop": crop_enc,
    "seed": seed_enc,
    "fert": fert_enc,
    "pest": pest_enc,
    "irr": irr_enc
}

with open("encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

# -------------------------
# Convert dates
# -------------------------
df['PlantingDate'] = pd.to_datetime(df['PlantingDate'], dayfirst=True)
df['HarvestDate'] = pd.to_datetime(df['HarvestDate'], dayfirst=True)

df['PlantingDate'] = df['PlantingDate'].map(pd.Timestamp.toordinal)
df['HarvestDate'] = df['HarvestDate'].map(pd.Timestamp.toordinal)

# -------------------------
# FEATURES / TARGET
# -------------------------
X = df[[
    "CropType",
    "Hectares",
    "PlantingDate",
    "SeedType",
    "FertilizerUsed",
    "PesticideType",
    "Irrigation",
    "HarvestDate"
]]

y = df["Predicted_Yield_sacks"]

# -------------------------
# TRAIN MODEL
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ model.pkl and encoders.pkl saved successfully!")