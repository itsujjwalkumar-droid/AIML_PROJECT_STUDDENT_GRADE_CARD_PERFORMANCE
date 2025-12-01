import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
import matplotlib.pyplot as plt

#--------------------------------------------
# 1. LOAD DATA
#--------------------------------------------
df = pd.read_csv("student_dataset.csv")

#--------------------------------------------
# 2. DROP TEXT COLUMNS
#--------------------------------------------
drop_cols = ['Student_Names','Comment','School Name','Student Address']
for col in drop_cols:
    if col in df.columns:
        df = df.drop(col, axis=1)

df = df.dropna()

#--------------------------------------------
# 3. LABEL ENCODE GRADE
#--------------------------------------------
label = LabelEncoder()
df["Grade"] = label.fit_transform(df["Grade"])

#--------------------------------------------
# 4. PASS / FAIL COLUMN
#--------------------------------------------
df["Pass_Fail"] = df["Grade"].apply(lambda x: 1 if x >= 2 else 0)

#--------------------------------------------
# 5. FEATURES + TARGET
#--------------------------------------------
X = df[['Math','Physics','Chemistry']]
y = df['Grade']
y_pass = df['Pass_Fail']

#--------------------------------------------
# 6. SCALE DATA
#--------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#--------------------------------------------
# 7. PCA
#--------------------------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

#--------------------------------------------
# 8. TRAIN/TEST SPLIT
#--------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

#=====================================================
# 🔵 MODEL 1: LINEAR REGRESSION
#=====================================================
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

lr_mse = mean_squared_error(y_test, lr_pred)
lr_rmse = np.sqrt(lr_mse)
lr_r2 = r2_score(y_test, lr_pred)

#=====================================================
# 🟢 MODEL 2: RANDOM FOREST REGRESSION
#=====================================================
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_pred)

#=====================================================
# 🟠 MODEL 3: DECISION TREE REGRESSION
#=====================================================
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

dt_mse = mean_squared_error(y_test, dt_pred)
dt_rmse = np.sqrt(dt_mse)
dt_r2 = r2_score(y_test, dt_pred)

#=====================================================
# 📊 PRINT RESULTS
#=====================================================

print("\n🔵 LINEAR REGRESSION")
print("-----------------------------")
print("MSE :", lr_mse)
print("RMSE:", lr_rmse)
print("R2  :", lr_r2)

print("\n🟢 RANDOM FOREST REGRESSION")
print("-----------------------------")
print("MSE :", rf_mse)
print("RMSE:", rf_rmse)
print("R2  :", rf_r2)

print("\n🟠 DECISION TREE REGRESSION")
print("-----------------------------")
print("MSE :", dt_mse)
print("RMSE:", dt_rmse)
print("R2  :", dt_r2)

#=====================================================
# 📘 COMPARISON TABLE
#=====================================================

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Decision Tree"],
    "MSE": [lr_mse, rf_mse, dt_mse],
    "RMSE": [lr_rmse, rf_rmse, dt_rmse],
    "R2 Score": [lr_r2, rf_r2, dt_r2]
})

print("\n📊 MODEL COMPARISON TABLE")
print(comparison)

#=====================================================
# 👍 PASS / FAIL MODEL (CLASSIFICATION)
#=====================================================
Xp_train, Xp_test, yp_train, yp_test = train_test_split(
    X_pca, y_pass, test_size=0.2, random_state=42
)

logreg = LogisticRegression()
logreg.fit(Xp_train, yp_train)
yp_pred = logreg.predict(Xp_test)
yp_prob = logreg.predict_proba(Xp_test)[:, 1]

print("\nPASS/FAIL ACCURACY:", accuracy_score(yp_test, yp_pred))

#=====================================================
# FAIL PROBABILITY TABLE
#=====================================================
fail_prob_df = pd.DataFrame({
    "Actual_PassFail": yp_test.values,
    "Predicted_PassFail": yp_pred,
    "Fail_Probability(%)": (yp_prob * 100).round(2)
})

print("\nFAIL PROBABILITY (%) FOR STUDENTS")
print(fail_prob_df.head(10))

#=====================================================
# WEAK STUDENTS
#=====================================================
weak_students = fail_prob_df[
    (fail_prob_df["Fail_Probability(%)"] > 70) | 
    (fail_prob_df["Predicted_PassFail"] == 1)
]

print("\n⚠️ WEAK STUDENTS (HIGH RISK OF FAILING)")
print(weak_students)

#=====================================================
# TOP STUDENTS (Using Random Forest Predictions)
#=====================================================
all_predicted = rf.predict(X_pca)

top_students = pd.DataFrame({
    "Predicted_Grade": all_predicted
}).sort_values(by="Predicted_Grade", ascending=False).head(10)

print("\n🏆 TOP 10 STUDENTS BASED ON PREDICTED PERFORMANCE")
print(top_students)

#=====================================================
# 📈 PLOTS
#=====================================================

plt.figure(figsize=(8,5))
plt.scatter(y_test, lr_pred, color='blue', label='Linear Regression')
plt.scatter(y_test, rf_pred, color='green', label='Random Forest')
plt.scatter(y_test, dt_pred, color='orange', label='Decision Tree')
plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual vs Predicted (LR vs RF vs DT)")
plt.legend()
plt.show()

plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("PC Components")
plt.ylabel("Explained Variance")
plt.title("PCA Explained Variance")
plt.show() 
#=====================================================
# ✅ CONFUSION MATRIX (PASS/FAIL)
#=====================================================
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(yp_test, yp_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Pass/Fail")
plt.show()

#=====================================================
# ✅ ROC CURVE (PASS/FAIL)
#=====================================================
from sklearn.metrics import roc_curve, auc

fpr, tpr, _ = roc_curve(yp_test, yp_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], 'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Pass/Fail")
plt.legend()
plt.show()

#=====================================================
# ✅ BAR CHART COMPARISON (R2 SCORE)
#=====================================================
models = ["Linear Reg", "Random Forest", "Decision Tree"]
r2_values = [lr_r2, rf_r2, dt_r2]

plt.figure(figsize=(7,5))
plt.bar(models, r2_values, color=["blue", "green", "orange"])
plt.xlabel("Models")
plt.ylabel("R² Score")
plt.title("Model Performance Comparison")
plt.show()

#=====================================================
# ✅ EXPORT PASS/FAIL PREDICTIONS TO EXCEL
#=====================================================
fail_prob_df.to_excel("pass_fail_predictions.xlsx", index=False)
print("\nExcel File Saved: pass_fail_predictions.xlsx")

print("\n✔ GUI Removed Successfully. No Interface Loaded.")
