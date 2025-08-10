import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# -------------------------
# 🏦 Credit Card Fraud Model
# -------------------------
print("🔄 Training Credit Card Fraud Model...")
credit_df = pd.read_csv("creditcard.csv")

X_credit = credit_df.drop('Class', axis=1)
y_credit = credit_df['Class']

X_credit = X_credit[:10000]
y_credit = y_credit[:10000]

Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_credit, y_credit, test_size=0.2, random_state=42)

credit_model = RandomForestClassifier(n_estimators=20, random_state=42)
credit_model.fit(Xc_train, yc_train)

joblib.dump(credit_model, "credit_model.pkl")
print("✅ Credit Card Model saved as credit_model.pkl")

# -------------------------
# 🏦 Bank Transaction Fraud Model
# -------------------------
print("🔄 Training Bank Fraud Model...")
bank_df = pd.read_csv("bank_sample.csv")

bank_df_encoded = pd.get_dummies(bank_df, columns=["TransactionType", "Location"], drop_first=True)

X_bank = bank_df_encoded.drop(['TransactionID', 'AccountNumber', 'TransactionDate', 'IsFraud'], axis=1)
y_bank = bank_df_encoded['IsFraud']

Xb_train, Xb_test, yb_train, yb_test = train_test_split(X_bank, y_bank, test_size=0.2, random_state=42)

bank_model = RandomForestClassifier(n_estimators=20, random_state=42)
bank_model.fit(Xb_train, yb_train)

joblib.dump(bank_model, "bank_model.pkl")
print("✅ Bank Model saved as bank_model.pkl")
