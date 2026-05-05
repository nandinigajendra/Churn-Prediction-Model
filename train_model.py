import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("🚀 Starting Customer Churn Model Training...")

# 1. Generate Mock Customer Data
np.random.seed(42)
n_samples = 2000

data = {
    'Age': np.random.randint(18, 70, size=n_samples),
    'MonthlyCharge': np.random.uniform(20.0, 150.0, size=n_samples),
    'TenureMonths': np.random.randint(1, 72, size=n_samples),
    'SupportCalls': np.random.randint(0, 10, size=n_samples),
    'IsPremium': np.random.choice([0, 1], size=n_samples)
}

df = pd.DataFrame(data)

# Introduce logic for 'Churn' (Target Variable)
# Higher support calls, lower tenure, and higher monthly charge increase churn probability
churn_prob = (df['SupportCalls'] * 0.1) - (df['TenureMonths'] * 0.01) + (df['MonthlyCharge'] * 0.002)
# Add some random noise
churn_prob += np.random.normal(0, 0.2, n_samples)
# Convert to binary
df['Churn'] = (churn_prob > np.median(churn_prob)).astype(int)

print(f"Data generated. Target distribution:\n{df['Churn'].value_counts()}")

# 2. Prepare Features and Target
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the Model
print("\n⚙️ Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate the Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 5. Save the Model
import os
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/churn_rf_model.pkl')
print("\n💾 Model saved successfully to 'models/churn_rf_model.pkl'")
