# 🤖 Customer Churn Prediction Model

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

A Machine Learning Data Science project that predicts customer churn (cancellations) using a **Random Forest Classifier**. By analyzing customer behavior such as monthly charges, tenure, and support call frequency, this model identifies at-risk customers so businesses can take proactive retention measures.

## 🚀 Features
- **Data Generation & Feature Engineering**: Creates synthetic, realistic customer behavior data.
- **Predictive Modeling**: Trains an ensemble `RandomForestClassifier` from Scikit-Learn.
- **Evaluation**: Outputs comprehensive metrics including Accuracy and a Classification Report (Precision, Recall, F1-Score).
- **Inference Script**: A separate prediction script to load the saved model (`joblib`) and analyze new customer data.

## 🛠️ Tech Stack
- **Machine Learning**: `scikit-learn`
- **Data Manipulation**: `pandas`, `numpy`
- **Model Persistence**: `joblib`

## 🏃‍♂️ How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/Churn_Prediction.git
   cd Churn_Prediction
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train the model (this will generate the data and save the model to `models/`):
   ```bash
   python train_model.py
   ```
4. Run the prediction script to test the model on new data:
   ```bash
   python predict.py
   ```

## 📊 Sample Output
```
⚙️ Training Random Forest Classifier...

✅ Model Accuracy: 87.50%

Classification Report:
              precision    recall  f1-score   support
...
```
