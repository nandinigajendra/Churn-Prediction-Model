import joblib
import pandas as pd

# Load the trained model
try:
    model = joblib.load('models/churn_rf_model.pkl')
    print("✅ Model loaded successfully.")
except FileNotFoundError:
    print("❌ Model not found! Please run train_model.py first.")
    exit()

# Sample new customer data
new_customers = pd.DataFrame({
    'Age': [25, 45, 60],
    'MonthlyCharge': [120.5, 45.0, 85.0],
    'TenureMonths': [2, 36, 12],
    'SupportCalls': [5, 1, 0],
    'IsPremium': [1, 0, 1]
})

print("\n🔍 Analyzing new customers...")
predictions = model.predict(new_customers)
probabilities = model.predict_proba(new_customers)[:, 1]

# Display Results
for i, prob in enumerate(probabilities):
    status = "🔴 Likely to Churn" if predictions[i] == 1 else "🟢 Likely to Stay"
    print(f"Customer {i+1}: {status} (Churn Probability: {prob*100:.1f}%)")
