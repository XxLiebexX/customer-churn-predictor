import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (roc_auc_score, precision_score,
                             recall_score, confusion_matrix,
                             classification_report, RocCurveDisplay)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# ── 1. Load ───────────────────────────────────────────────
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print("Shape:", df.shape)

# ── 2. Clean ──────────────────────────────────────────────
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop('customerID', axis=1, inplace=True)

# ── 3. Encode ─────────────────────────────────────────────
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

# ── 4. Feature Engineering ────────────────────────────────
df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['tenure'] + 1)
df['TenureGroup'] = pd.cut(df['tenure'], bins=[0,12,24,48,60,72], labels=[1,2,3,4,5])
df['TenureGroup'] = df['TenureGroup'].astype(int)
df['MultipleServices'] = (df['PhoneService'] + df['OnlineSecurity'] +
                          df['OnlineBackup'] + df['DeviceProtection'] +
                          df['TechSupport'] + df['StreamingTV'] +
                          df['StreamingMovies'])
df['IsNewCustomer'] = (df['tenure'] <= 12).astype(int)
df['IsLongTermCustomer'] = (df['tenure'] >= 48).astype(int)
df['HighSpender'] = (df['MonthlyCharges'] > df['MonthlyCharges'].median()).astype(int)
df['ChargePerService'] = df['MonthlyCharges'] / (df['MultipleServices'] + 1)
print(f"Features: {df.shape[1]}")

# ── 5. Split ──────────────────────────────────────────────
X = df.drop('Churn', axis=1)
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ── 6. SMOTE ──────────────────────────────────────────────
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"After SMOTE: {pd.Series(y_train_sm).value_counts().to_dict()}")

# ── 7. Scale ──────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train_sm), columns=X.columns)
X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

# ── 8. Logistic Regression ────────────────────────────────
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train_sm)
lr_pred = lr.predict(X_test_sc)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test_sc)[:,1])
print(f"\n── Logistic Regression ── ROC-AUC: {lr_auc:.4f}")
print(classification_report(y_test, lr_pred))

# ── 9. Random Forest ─────────────────────────────────────
rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                             class_weight='balanced', random_state=42)
rf.fit(X_train_sc, y_train_sm)
rf_pred = rf.predict(X_test_sc)
rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test_sc)[:,1])
print(f"\n── Random Forest ── ROC-AUC: {rf_auc:.4f}")
print(classification_report(y_test, rf_pred))

# ── 10. XGBoost ───────────────────────────────────────────
final_xgb = XGBClassifier(
    n_estimators=1000,
    max_depth=3,
    learning_rate=0.01,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=3,
    gamma=0.2,
    reg_alpha=0.5,
    reg_lambda=2.0,
    eval_metric='auc',
    early_stopping_rounds=50,
    random_state=42
)
final_xgb.fit(X_train_sc, y_train_sm,
              eval_set=[(X_test_sc, y_test)],
              verbose=False)
final_pred = final_xgb.predict(X_test_sc)
final_auc = roc_auc_score(y_test, final_xgb.predict_proba(X_test_sc)[:,1])
print(f"\n── XGBoost ── ROC-AUC: {final_auc:.4f}")
print(classification_report(y_test, final_pred))

# ── 11. Ensemble ──────────────────────────────────────────
ensemble = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression(max_iter=1000, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)),
        ('xgb', XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.03,
                               eval_metric='logloss', random_state=42))
    ],
    voting='soft'
)
ensemble.fit(X_train_sc, y_train_sm)
ens_pred = ensemble.predict(X_test_sc)
ens_auc = roc_auc_score(y_test, ensemble.predict_proba(X_test_sc)[:,1])
print(f"\n── Ensemble ── ROC-AUC: {ens_auc:.4f}")
print(classification_report(y_test, ens_pred))

# ── 12. Best Model ────────────────────────────────────────
best_auc = max(lr_auc, rf_auc, final_auc, ens_auc)
if ens_auc == best_auc:
    best_pred = ens_pred
elif final_auc == best_auc:
    best_pred = final_pred
elif rf_auc == best_auc:
    best_pred = rf_pred
else:
    best_pred = lr_pred

# ── 13. Plots ─────────────────────────────────────────────
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, best_pred),
            annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Churn','Churn'],
            yticklabels=['No Churn','Churn'])
plt.title('Best Model Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png')

import joblib

# Save best model and scaler
joblib.dump(ensemble, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(list(X.columns), 'features.pkl')
print("✅ Model saved!")








plt.figure()
feat_imp = pd.Series(final_xgb.feature_importances_, index=X.columns)
feat_imp.nlargest(10).plot(kind='barh', color='steelblue')
plt.title('Top 10 Feature Importances')
plt.tight_layout()
plt.savefig('feature_importance.png')

plt.figure()
RocCurveDisplay.from_estimator(final_xgb, X_test_sc, y_test)
plt.title('ROC Curve - XGBoost')
plt.tight_layout()
plt.savefig('roc_curve.png')

print(f"\n🎉 Done!")
print(f"LR ROC-AUC:       {lr_auc:.4f}")
print(f"RF ROC-AUC:       {rf_auc:.4f}")
print(f"XGBoost ROC-AUC:  {final_auc:.4f}")
print(f"Ensemble ROC-AUC: {ens_auc:.4f}")
print(f"\nBest ROC-AUC:  {best_auc:.4f}")
print(f"Precision:     {precision_score(y_test, best_pred):.4f}")
print(f"Recall:        {recall_score(y_test, best_pred):.4f}")



