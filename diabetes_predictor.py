import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Generate sample patient data (reproducible)
np.random.seed(42)
n = 300

glucose = np.random.normal(120, 30, n).clip(60, 200)
bmi = np.random.normal(28, 6, n).clip(15, 50)
age = np.random.randint(21, 70, n)
blood_pressure = np.random.normal(72, 12, n).clip(40, 110)

# Risk score: higher glucose, BMI and age raise the chance of diabetes
risk = 0.05 * (glucose - 120) + 0.1 * (bmi - 28) + 0.03 * (age - 40)
prob = 1 / (1 + np.exp(-risk))
outcome = (np.random.rand(n) < prob).astype(int)

df = pd.DataFrame({
    'Glucose': glucose.round(1),
    'BMI': bmi.round(1),
    'Age': age,
    'BloodPressure': blood_pressure.round(1),
    'Outcome': outcome
})

print("=== Diabetes Dataset ===")
print(f"Total Patients: {len(df)}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nOutcome Distribution (0 = No Diabetes, 1 = Diabetes):")
print(df['Outcome'].value_counts())
# Prepare data
features = ['Glucose', 'BMI', 'Age', 'BloodPressure']
X = df[features]
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features so they're on a similar range
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("\n=== Model Performance ===")
print(f"Accuracy: {accuracy*100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

# Which features matter most?
print("=== Feature Importance (coefficients) ===")
for name, coef in sorted(zip(features, model.coef_[0]), key=lambda x: abs(x[1]), reverse=True):
    print(f"{name}: {coef:.2f}")

# Predict
print("\n=== Diabetes Risk Predictor ===")
while True:
    inp = input("\nEnter Glucose, BMI, Age, BloodPressure separated by commas (or 'quit'): ")
    if inp.lower() == 'quit':
        break
    try:
        values = [float(x) for x in inp.split(',')]
        data = pd.DataFrame([values], columns=features)
        data_scaled = scaler.transform(data)
        pred = model.predict(data_scaled)[0]
        prob = model.predict_proba(data_scaled)[0][1] * 100
        result = "Diabetes risk: HIGH" if pred == 1 else "Diabetes risk: LOW"
        print(f"{result} (probability: {prob:.1f}%)")
    except Exception:
        print("Invalid input! Enter 4 numbers separated by commas.")