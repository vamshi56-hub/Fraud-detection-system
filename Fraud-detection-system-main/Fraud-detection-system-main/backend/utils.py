import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_credit_model():
    data = pd.read_csv('data/credit_card.csv')
    X = data.drop(['Class'], axis=1)
    y = data['Class']
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)

    joblib.dump(model, 'backend/credit_model.pkl')

def train_bank_model():
    data = pd.read_csv('data/bank_transactions.csv')
    X = data.drop(['is_fraud'], axis=1)
    y = data['is_fraud']
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)

    joblib.dump(model, 'backend/bank_model.pkl')
