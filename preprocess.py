# preprocess.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

# 1️⃣ Load dataset
df = pd.read_csv("data.csv")
print("Original Data:\n", df.head())

# 2️⃣ Handle missing values
imputer = SimpleImputer(strategy='mean')
df[['age', 'salary']] = imputer.fit_transform(df[['age', 'salary']])

# 3️⃣ Encode categorical columns
label_encoder = LabelEncoder()
df['city'] = label_encoder.fit_transform(df['city'])

# 4️⃣ Normalize numeric features
scaler = StandardScaler()
df[['age', 'salary']] = scaler.fit_transform(df[['age', 'salary']])

# 5️⃣ Split features and target
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Save preprocessed data and objects
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

joblib.dump(scaler, "scaler.joblib")
joblib.dump(label_encoder, "label_encoder.joblib")

print("\n✅ Data Preprocessing Complete!")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
