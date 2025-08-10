from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import os

app = Flask(__name__)
CORS(app)

# Ensure models exist
if not os.path.exists('credit_model.pkl') or not os.path.exists('bank_model.pkl'):
    raise FileNotFoundError("Trained model files not found. Run train_model.py first.")

# Load models
credit_model = joblib.load('credit_model.pkl')
bank_model = joblib.load('bank_model.pkl')

@app.route('/')
def home():
    return "✅ Fraud Detection API Running"

@app.route('/predict/credit', methods=['POST'])
def predict_credit():
    try:
        file = request.files['file']
        df = pd.read_csv(file)

        # Drop target if exists
        if 'Class' in df.columns:
            df = df.drop('Class', axis=1)

        preds = credit_model.predict(df)
        fraud_count = int(sum(preds))

        return jsonify({
            "total": len(preds),
            "fraud": fraud_count,
            "normal": int(len(preds) - fraud_count)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/predict/bank', methods=['POST'])
def predict_bank():
    try:
        file = request.files['file']
        df = pd.read_csv(file)

        # Convert categorical data to numeric (like during training)
        df = pd.get_dummies(df, columns=["TransactionType", "Location"], drop_first=True)

        # Drop unneeded columns
        columns_to_drop = ['TransactionID', 'AccountNumber', 'TransactionDate', 'IsFraud']
        df = df.drop([col for col in columns_to_drop if col in df.columns], axis=1)

        preds = bank_model.predict(df)
        fraud_count = int(sum(preds))

        return jsonify({
            "total": len(preds),
            "fraud": fraud_count,
            "normal": int(len(preds) - fraud_count)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
