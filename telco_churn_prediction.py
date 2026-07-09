# 电信客户流失预测 - 大数据挖掘分析课程设计

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. 数据加载与探索 ====================
# 数据下载地址：https://www.kaggle.com/datasets/blastchar/telco-customer-churn
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print("数据集形状:", df.shape)
print(df.head())

# 缺失值检查
print("\n缺失值统计:")
print(df.isnull().sum())

# 目标变量分布
print("\n流失率分布:")
print(df['Churn'].value_counts(normalize=True))

# ==================== 2. 数据清洗与特征工程 ====================
# TotalCharges转数值，空值填0
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(0, inplace=True)

# SeniorCitizen转分类
df['SeniorCitizen'] = df['SeniorCitizen'].map({1: 'Yes', 0: 'No'})

# 二元特征编码
binary_map = {'Yes': 1, 'No': 0}
binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
for col in binary_cols:
    df[col] = df[col].map(binary_map)
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

# 多分类One-Hot编码
multi_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity',
              'OnlineBackup', 'DeviceProtection', 'TechSupport',
              'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod',
              'SeniorCitizen']
df = pd.get_dummies(df, columns=multi_cols, drop_first=True)

# 衍生特征
df['ServiceCount'] = df[['OnlineSecurity_Yes', 'OnlineBackup_Yes',
                          'DeviceProtection_Yes', 'TechSupport_Yes',
                          'StreamingTV_Yes', 'StreamingMovies_Yes']].sum(axis=1)
df['IsAutoPay'] = df['PaymentMethod_Credit card (automatic)'] | df['PaymentMethod_Bank transfer (automatic)']

# 去除ID列
X = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn']

# 数据集划分（分层抽样）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# 标准化（用于逻辑回归）
scaler = StandardScaler()
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

print("\n训练集形状:", X_train.shape)
print("测试集形状:", X_test.shape)

# ==================== 3. 模型训练与评估 ====================
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(f"\n{'='*40}")
    print(f"模型: {name}")
    print(f"准确率: {accuracy_score(y_test, y_pred):.3f}")
    print(f"精确率: {precision_score(y_test, y_pred):.3f}")
    print(f"召回率: {recall_score(y_test, y_pred):.3f}")
    print(f"F1分数: {f1_score(y_test, y_pred):.3f}")
    print(f"AUC-ROC: {roc_auc_score(y_test, y_prob):.3f}")
    print("\n混淆矩阵:")
    print(confusion_matrix(y_test, y_pred))
    return {
        'model': name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_prob)
    }

# 3.1 逻辑回归
lr = LogisticRegression(C=1.0, penalty='l2', solver='liblinear',
                        class_weight='balanced', max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_result = evaluate_model(lr, X_test_scaled, y_test, '逻辑回归')

# 3.2 决策树
dt = DecisionTreeClassifier(max_depth=6, min_samples_split=20,
                            min_samples_leaf=10, criterion='gini',
                            class_weight='balanced', random_state=42)
dt.fit(X_train, y_train)
dt_result = evaluate_model(dt, X_test, y_test, '决策树')

# 3.3 随机森林
rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                            min_samples_split=10, min_samples_leaf=5,
                            max_features='sqrt', class_weight='balanced',
                            random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_result = evaluate_model(rf, X_test, y_test, '随机森林')

# 3.4 XGBoost
try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1,
                        subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                        scale_pos_weight=2.76, use_label_encoder=False,
                        eval_metric='logloss', random_state=42)
    xgb.fit(X_train, y_train)
    xgb_result = evaluate_model(xgb, X_test, y_test, 'XGBoost')

    # 特征重要性
    feat_imp = pd.DataFrame({'feature': X.columns, 'importance': xgb.feature_importances_})
    feat_imp = feat_imp.sort_values('importance', ascending=False).head(10)
    print("\nTop10特征重要性(XGBoost):")
    print(feat_imp)
except ImportError:
    print("\n未安装xgboost，跳过XGBoost模型。请运行: pip install xgboost")
    xgb_result = None

# ==================== 4. 模型对比汇总 ====================
results = [lr_result, dt_result, rf_result]
if xgb_result:
    results.append(xgb_result)

result_df = pd.DataFrame(results)
print("\n" + "="*50)
print("模型性能对比汇总:")
print(result_df.round(3).to_string(index=False))

# ==================== 5. 单案例预测 ====================
sample_idx = 0
sample = X_test.iloc[[sample_idx]]
prob = xgb.predict_proba(sample)[0][1] if xgb_result else rf.predict_proba(sample)[0][1]
print(f"\n样本{sample_idx}预测流失概率: {prob:.3f}")
print(f"实际标签: {y_test.iloc[sample_idx]}")
