# Ismet Bugra Ozler - 25002059
# Model training

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pyodbc
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score, precision_score, recall_score, roc_curve, precision_recall_curve
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')

CONNECTION_STRING = "DRIVER={ODBC Driver 17 for SQL Server};SERVER=(LocalDb)\\MSSQLLocalDB;DATABASE=ISGB_ISKAZASI_BUGRA;Trusted_Connection=yes"
THRESHOLD = 0.40
RANDOM_STATE = 42

os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)


# load data
conn = pyodbc.connect(CONNECTION_STRING)
accidents = pd.read_sql("SELECT * FROM dbo.ISGB_PROCESSED_DATA", conn)
conn.close()

print(f"Loaded {len(accidents)} records")

accidents['accident_datetime'] = pd.to_datetime(accidents['accident_datetime'])

# time features
accidents['hour'] = accidents['accident_datetime'].dt.hour
accidents['day_of_week'] = accidents['accident_datetime'].dt.dayofweek
accidents['month'] = accidents['accident_datetime'].dt.month
accidents['is_weekend'] = (accidents['day_of_week'] >= 5).astype(int)

# convert bool to int
bool_cols = accidents.select_dtypes(include='bool').columns
accidents[bool_cols] = accidents[bool_cols].astype(int)

# features
exclude = ['id', 'accident_datetime', 'datetime', 'date', 'accident_occurred', 'accident_count']
feature_cols = [c for c in accidents.columns if c not in exclude and accidents[c].dtype in ['int64', 'float64', 'int32']]

X = accidents[feature_cols]
y = accidents['accident_occurred'].astype(int)

print(f"Features: {len(feature_cols)}")


# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# models
models = {
    'Logistic': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE),
    'DecisionTree': DecisionTreeClassifier(max_depth=10, class_weight='balanced', random_state=RANDOM_STATE),
    'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=RANDOM_STATE),
    'GradientBoost': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE),
    'XGBoost': XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='logloss')
}

results = {}

print("\nTraining models...")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_proba >= THRESHOLD).astype(int)
    
    metrics = {
        'accuracy': (y_test == y_pred).mean(),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba)
    }
    metrics['y_pred'] = y_pred
    metrics['y_proba'] = y_proba
    metrics['model'] = model
    results[name] = metrics
    
    cv = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='f1', n_jobs=1)
    print(f"  {name}: F1={metrics['f1']:.3f}, AUC={metrics['auc']:.3f}, CV={cv.mean():.3f}")
    
    with open(f"models/{name.lower()}.pkl", 'wb') as f:
        pickle.dump(model, f)


#xgboost tuning
print("\nTuning XGBoost...")
grid = GridSearchCV(
    XGBClassifier(random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='logloss'),
    {'n_estimators': [50, 100, 150], 'max_depth': [3, 5, 7], 'learning_rate': [0.05, 0.1, 0.2]},
    cv=3, scoring='f1', n_jobs=1
)
grid.fit(X_train_scaled, y_train)

best_xgb = grid.best_estimator_
y_proba_tuned = best_xgb.predict_proba(X_test_scaled)[:, 1]
y_pred_tuned = (y_proba_tuned >= THRESHOLD).astype(int)

tuned_metrics = {
    'accuracy': (y_test == y_pred_tuned).mean(),
    'precision': precision_score(y_test, y_pred_tuned),
    'recall': recall_score(y_test, y_pred_tuned),
    'f1': f1_score(y_test, y_pred_tuned),
    'auc': roc_auc_score(y_test, y_proba_tuned)
}
tuned_metrics['y_pred'] = y_pred_tuned
tuned_metrics['y_proba'] = y_proba_tuned
tuned_metrics['model'] = best_xgb
results['XGBoost_Tuned'] = tuned_metrics

print(f"  Best params: {grid.best_params_}")
print(f"  XGBoost_Tuned: F1={tuned_metrics['f1']:.3f}, AUC={tuned_metrics['auc']:.3f}")


# best model
best_name = max(results.keys(), key=lambda k: results[k]['f1'])
best = results[best_name]
print(f"\nBest: {best_name} (F1={best['f1']:.4f})")


# confusion matrix for best model
cm = confusion_matrix(y_test, best['y_pred'])

# feature importance for best model
feature_importance = None
if hasattr(best['model'], 'feature_importances_'):
    feature_importance = [
        {'feature': f, 'importance': float(i)} 
        for f, i in zip(feature_cols, best['model'].feature_importances_)
    ]

# all models summary for dashboard
all_models_summary = {
    name: {
        'accuracy': float(res['accuracy']),
        'precision': float(res['precision']),
        'recall': float(res['recall']),
        'f1': float(res['f1']),
        'auc': float(res['auc'])
    }
    for name, res in results.items()
}

# ROC and PR curve data for dashboard
roc_data = {}
pr_data = {}
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    prec, rec, _ = precision_recall_curve(y_test, res['y_proba'])
    roc_data[name] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
    pr_data[name] = {'precision': prec.tolist(), 'recall': rec.tolist()}

# save model with all data for dashboard
with open('models/best_model.pkl', 'wb') as f:
    pickle.dump({
        'model': best['model'],
        'scaler': scaler,
        'features': feature_cols,
        'threshold': THRESHOLD,
        'metrics': {k: float(v) for k, v in best.items() if k not in ['y_pred', 'y_proba', 'model']},
        'confusion_matrix': cm.tolist(),
        'feature_importance': feature_importance,
        'all_models': all_models_summary,
        'best_model_name': best_name,
        'best_params': grid.best_params_,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'roc_data': roc_data,
        'pr_data': pr_data
    }, f)

with open('ml_data.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_train_scaled, 'X_test': X_test_scaled,
        'y_train': y_train, 'y_test': y_test,
        'features': feature_cols, 'scaler': scaler
    }, f)


# plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    axes[0].plot(fpr, tpr, label=f"{name} ({res['auc']:.3f})")

axes[0].plot([0, 1], [0, 1], 'k--')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curves')
axes[0].legend(loc='lower right')

model_names = list(results.keys())
x = np.arange(len(model_names))
width = 0.2

for i, metric in enumerate(['f1', 'auc', 'precision', 'recall']):
    vals = [results[m][metric] for m in model_names]
    axes[1].bar(x + i*width, vals, width, label=metric)

axes[1].set_xticks(x + width * 1.5)
axes[1].set_xticklabels(model_names, rotation=45, ha='right')
axes[1].set_ylabel('Score')
axes[1].set_title('Model Comparison')
axes[1].legend()
axes[1].set_ylim(0, 1)

plt.tight_layout()
plt.savefig('results/model_comparison.png')
plt.close()


# feature importance
if hasattr(best['model'], 'feature_importances_'):
    fi = pd.DataFrame({'feature': feature_cols, 'importance': best['model'].feature_importances_})
    fi = fi.sort_values('importance', ascending=True).tail(12)
    
    plt.figure(figsize=(10, 6))
    plt.barh(fi['feature'], fi['importance'])
    plt.xlabel('Importance')
    plt.title(f'Feature Importance - {best_name}')
    plt.tight_layout()
    plt.savefig('results/feature_importance.png')
    plt.close()


# threshold analysis
prec, rec, thresh = precision_recall_curve(y_test, best['y_proba'])
f1_vals = np.where(prec[:-1] + rec[:-1] > 0, 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1]), 0)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(thresh, f1_vals, 'g-')
axes[0].axvline(x=THRESHOLD, color='red', linestyle='--', label=f'Selected ({THRESHOLD})')
axes[0].axvline(x=0.5, color='blue', linestyle=':', alpha=0.5, label='Default (0.5)')
axes[0].set_xlabel('Threshold')
axes[0].set_ylabel('F1-Score')
axes[0].set_title('F1 vs Threshold')
axes[0].legend()

axes[1].plot(thresh, prec[:-1], 'b-', label='Precision')
axes[1].plot(thresh, rec[:-1], 'r-', label='Recall')
axes[1].axvline(x=THRESHOLD, color='green', linestyle='--')
axes[1].set_xlabel('Threshold')
axes[1].set_ylabel('Score')
axes[1].set_title('Precision-Recall vs Threshold')
axes[1].legend()

plt.tight_layout()
plt.savefig('results/threshold_analysis.png')
plt.close()


#confusion matrix
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Accident', 'Accident'],
            yticklabels=['No Accident', 'Accident'])
plt.title(f'Confusion Matrix - {best_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png')
plt.close()


# save results csv
pd.DataFrame({
    name: {k: v for k, v in res.items() if k not in ['y_pred', 'y_proba', 'model']}
    for name, res in results.items()
}).T.round(4).to_csv('results/model_comparison.csv')

print(f"\n{best_name} Report:")
print(classification_report(y_test, best['y_pred'], target_names=['No Accident', 'Accident']))

print("Done")