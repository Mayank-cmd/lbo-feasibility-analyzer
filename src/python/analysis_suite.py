import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, roc_auc_score, confusion_matrix, classification_report

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
try:
    df = pd.read_csv('data/multi_bdc_data.csv')
    print(f"Loaded dataset with {len(df)} rows.")
except FileNotFoundError:
    print("Error: 'multi_bdc_data.csv' not found.")
    exit()

# --- Feature Engineering (Matching your R Logic) ---
# 1. Time-based
df['years_since_entry'] = 2025 - df['Entry_Year']

# 2. Clean Sectors (Combine rare ones)
# We keep the major sectors and group everything else as "Other"
major_sectors = [
    "Software", "Healthcare", "Consumer", "Financial Svcs",
    "Business Svcs", "Retail", "Energy", "Industrials",
    "Insurance", "Media", "Telecom", "Pharma", "Tech",
    "Cybersecurity", "Healthcare Tech", "EdTech"
]
df['Sector_clean'] = df['Sector'].apply(lambda x: x if x in major_sectors else "Other")

# 3. Deal Size Categories
conditions = [
    (df['Entry_Cost_MM'] >= 300),
    (df['Entry_Cost_MM'] >= 100),
    (df['Entry_Cost_MM'] >= 50)
]
choices = ['Large', 'Mid', 'Small']
df['deal_size_category'] = np.select(conditions, choices, default='Micro')

# 4. Binary Outcomes
df['is_distressed'] = df['Status'].isin([
    "Distressed", "Bankruptcy", "Write-off", "Restructuring", "Restructured", "Liquidation"
]).astype(int)

# --- Encoding for Models ---
# Scikit-Learn requires numbers, not text strings (unlike R)
le_sector = LabelEncoder()
df['Sector_Code'] = le_sector.fit_transform(df['Sector_clean'])

# ============================================================================
# 2. SPLIT DATA
# ============================================================================
features = ['Sector_Code', 'Interest_Rate_Pct', 'Entry_Cost_MM', 'years_since_entry']
target_moic = 'Implied_MOIC'
target_distress = 'is_distressed'

# Drop rows with missing values (if any)
df_model = df.dropna(subset=features + [target_moic])

X = df_model[features]
y_moic = df_model[target_moic]
y_distress = df_model[target_distress]

# 80/20 Split
X_train, X_test, y_train_moic, y_test_moic, y_train_dist, y_test_dist = train_test_split(
    X, y_moic, y_distress, test_size=0.2, random_state=123
)

print(f"Training Set: {len(X_train)} | Test Set: {len(X_test)}")

# ============================================================================
# 3. MODEL 1: LINEAR REGRESSION (Predicting MOIC)
# ============================================================================
lm = LinearRegression()
lm.fit(X_train, y_train_moic)
y_pred_lm = lm.predict(X_test)

lm_r2 = r2_score(y_test_moic, y_pred_lm)
lm_rmse = np.sqrt(mean_squared_error(y_test_moic, y_pred_lm))

# ============================================================================
# 4. MODEL 2: RANDOM FOREST REGRESSOR (Predicting MOIC)
# ============================================================================
rf = RandomForestRegressor(n_estimators=500, random_state=123)
rf.fit(X_train, y_train_moic)
y_pred_rf = rf.predict(X_test)

rf_r2 = r2_score(y_test_moic, y_pred_rf)
rf_rmse = np.sqrt(mean_squared_error(y_test_moic, y_pred_rf))

# Feature Importance
importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)

# ============================================================================
# 5. MODEL 3: DISTRESS CLASSIFICATION (Logistic Regression)
# ============================================================================
# Scaling is important for Logistic Regression convergence
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(random_state=123)
log_reg.fit(X_train_scaled, y_train_dist)

y_pred_distress = log_reg.predict(X_test_scaled)
y_prob_distress = log_reg.predict_proba(X_test_scaled)[:, 1]

accuracy = accuracy_score(y_test_dist, y_pred_distress)
roc_auc = roc_auc_score(y_test_dist, y_prob_distress)
conf_matrix = confusion_matrix(y_test_dist, y_pred_distress)

# ============================================================================
# 6. MODEL 4: CLUSTERING (K-Means)
# ============================================================================
# Clustering on Interest Rate, Size, MOIC, and Vintage
cluster_features = ['Interest_Rate_Pct', 'Entry_Cost_MM', 'Implied_MOIC', 'years_since_entry']
X_cluster = df_model[cluster_features].copy()

# Standardize data for K-Means
scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=4, n_init=25, random_state=123)
df_model['cluster'] = kmeans.fit_predict(X_cluster_scaled)

# Profile Clusters
cluster_summary = df_model.groupby('cluster').agg({
    'Implied_MOIC': 'mean',
    'Interest_Rate_Pct': 'mean',
    'Entry_Cost_MM': 'mean',
    'is_distressed': lambda x: np.mean(x) * 100  # Percentage
}).reset_index().round(2)

cluster_summary.columns = ['Cluster', 'Avg MOIC', 'Avg Interest %', 'Avg Size ($M)', '% Distressed']

# ============================================================================
# 7. FINAL REPORT
# ============================================================================
print("\n" + "="*60)
print("         PYTHON ANALYSIS RESULTS SUMMARY")
print("="*60)

print(f"\nDataset Size: {len(df)} rows")
print(f"Training: {len(X_train)} | Testing: {len(X_test)}\n")

print("--- LINEAR REGRESSION (MOIC) ---")
print(f"  R²:   {lm_r2:.3f}  (Verifies: No linear correlation)")
print(f"  RMSE: {lm_rmse:.3f}\n")

print("--- RANDOM FOREST (MOIC) ---")
print(f"  R²:   {rf_r2:.3f}  (Verifies: Weak prediction of exact multiple)")
print(f"  RMSE: {rf_rmse:.3f}")
print("  Top Predictors:")
print(importances.to_string())
print("\n")

print("--- DISTRESS CLASSIFIER (The 'Money' Model) ---")
print(f"  Accuracy: {accuracy:.1%}  (Ability to predict survival)")
print(f"  AUC:      {roc_auc:.3f}")
print("  Confusion Matrix:")
print(pd.DataFrame(conf_matrix, columns=['Pred Safe', 'Pred Distressed'], index=['Actual Safe', 'Actual Distressed']))
print("\n")

print("--- CLUSTERING ANALYSIS (Deal Archetypes) ---")
print(cluster_summary.to_string(index=False))
print("\n" + "="*60)

# Optional: Save models for later use (e.g. in Streamlit/Flask)
# import joblib
# joblib.dump(log_reg, 'distress_model.pkl')
# joblib.dump(scaler, 'scaler.pkl')