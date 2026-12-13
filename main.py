import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Loading network traffic dataset...")

file_path = "dataset/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
data = pd.read_csv(file_path)

# -------------------------------
# DATA CLEANING
# -------------------------------
data.replace([np.inf, -np.inf], np.nan, inplace=True)
data.dropna(inplace=True)
data.columns = data.columns.str.strip()

data['Label'] = data['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

X = data.drop('Label', axis=1)
y = data['Label']

# -------------------------------
# TRAIN-TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# -------------------------------
# FEATURE SCALING
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# MODEL TRAINING
# -------------------------------
print("\nTraining Random Forest Model...")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model Training Completed!")

# -------------------------------
# MODEL PREDICTIONS
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# MODEL EVALUATION
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# -------------------------------
# CONFUSION MATRIX GRAPH
# -------------------------------
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -------------------------------
# FEATURE IMPORTANCE GRAPH
# -------------------------------
importances = model.feature_importances_
feature_names = data.drop('Label', axis=1).columns

indices = np.argsort(importances)[-10:]
plt.figure(figsize=(10,6))
plt.barh(range(len(indices)), importances[indices])
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.title("Top 10 Important Features")
plt.xlabel("Importance")

plt.tight_layout()  # 🔥 prevents labels from being cut off
plt.show()


# -------------------------------
# SAVE TRAINED MODEL
# -------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/random_forest_model.pkl")

print("\nModel saved successfully in 'models/random_forest_model.pkl'")
print("\n🎉 PROJECT EXECUTED SUCCESSFULLY 🎉")
