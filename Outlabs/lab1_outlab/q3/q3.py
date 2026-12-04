import numpy as np
import pandas as pd
import sklearn.linear_model as lm
import sklearn.model_selection as ms
import sklearn

import matplotlib.pyplot as plt

df = pd.read_csv("air_quality_data.csv")

data = df.drop(columns="AQI")
AQI = df["AQI"]

X_train, X_test, y_train, y_test =  ms.train_test_split(
    data, AQI, test_size=0.2, shuffle=True, random_state=42
)

scaler = sklearn.preprocessing.StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)
'''
# # Task 1
# model = lm.LinearRegression(fit_intercept=True)

# model.fit(X_train, y_train)

# coeff_raw = model.coef_


# # model2 = lm.LinearRegression(fit_intercept=True)

# model.fit(X_train_std, y_train)

# coeff_std = model.coef_

# print(coeff_raw)
# print()
# print(coeff_std)


# # Task 2
# alphas = [0.01, 0.1, 1, 10, 100, 1000]
# log_alphas = np.log10(alphas)

# features = data.columns

# coeffs = []
# for i in range(6):
#     ridge_model = lm.Ridge(alpha=alphas[i])
#     ridge_model.fit(X_train, y_train)
#     coeffs.append(ridge_model.coef_)

# coeffs = pd.DataFrame(coeffs, columns=features)
# print(coeffs)

# plt.figure()
# for i, col in enumerate(features):
#     plt.scatter(log_alphas, coeffs.iloc[:,i], label=col)

# plt.legend()
# plt.savefig("t2.png")

# print()
# # Task 3
# std_coeffs = []
# for i in range(6):
#     std_ridge_model = lm.Ridge(alpha=alphas[i])
#     std_ridge_model.fit(X_train_std, y_train)
#     std_coeffs.append(std_ridge_model.coef_)

# std_coeffs = pd.DataFrame(std_coeffs, columns=features)
# print(std_coeffs)

# plt.figure()
# for i, col in enumerate(features):
#     plt.scatter(log_alphas, std_coeffs.iloc[:,i], label=col)

# plt.legend()
# plt.savefig("t3.png")

# Task 4
coeffs = []
for i in range(6):
    lasso_model = lm.Lasso(alpha=alphas[i])
    lasso_model.fit(X_train, y_train)
    coeffs.append(lasso_model.coef_)

coeffs = pd.DataFrame(coeffs, columns=features)
print(coeffs)

plt.figure()
for i, col in enumerate(features):
    plt.scatter(log_alphas, coeffs.iloc[:,i], label=col)

plt.legend()
plt.savefig("t4.png")

# Task 5
std_coeffs = []
for i in range(6):
    lasso_model = lm.Lasso(alpha=alphas[i])
    lasso_model.fit(X_train_std, y_train)
    std_coeffs.append(lasso_model.coef_)

std_coeffs = pd.DataFrame(std_coeffs, columns=features)
print(std_coeffs)

plt.figure()
for i, col in enumerate(features):
    plt.scatter(log_alphas, std_coeffs.iloc[:,i], label=col)

plt.legend()
plt.savefig("t5.png")
'''
# Task 6

# pm = X_train["PM25_ugm3"] > 200
# co = X_train["CO_ppm"] > 4

# overlap = pm & co

# print("PM2.5 > 200:",pm.sum())
# print("CO > 4:", co.sum())
# print("Overlap:", overlap.sum())
# print("Mostly same sensors given these few outliers")

# Task 6  -  Part 2
outlier_mask = (df["PM25_ugm3"] > 200) | (df["CO_ppm"] > 4)

# Data A
df_A = df[~outlier_mask].copy()
data_A = df_A.drop(columns="AQI")
AQI_A = df_A["AQI"]

iX_train, iX_test, iy_train, iy_test =  ms.train_test_split(
    data_A, AQI_A, test_size=0.2, shuffle=True, random_state=42
)

scaler = sklearn.preprocessing.StandardScaler()
train_A = scaler.fit_transform(iX_train)
test_A = scaler.transform(iX_test)

# Data B
scaler = sklearn.preprocessing.RobustScaler()
train_B = scaler.fit_transform(X_train)
test_B = scaler.transform(X_test)

# Task 6  -  Part 3
alphas = [0.01, 0.1, 1, 10, 100, 1000]
log_alphas = np.log10(alphas)

features = data.columns

# A
a_coeffs = []
for i in range(6):
    ridge_model = lm.Ridge(alpha=alphas[i])
    ridge_model.fit(train_A, iy_train)
    a_coeffs.append(ridge_model.coef_)

a_coeffs = pd.DataFrame(a_coeffs, columns=features)
print(a_coeffs)

plt.figure()
for i, col in enumerate(features):
    plt.plot(log_alphas, a_coeffs.iloc[:,i], label=col)

plt.legend()
plt.savefig("t6_3A.png")

# B
b_coeffs = []
for i in range(6):
    ridge_model = lm.Ridge(alpha=alphas[i])
    ridge_model.fit(train_B, y_train)
    b_coeffs.append(ridge_model.coef_)

b_coeffs = pd.DataFrame(b_coeffs, columns=features)
print(b_coeffs)

plt.figure()
for i, col in enumerate(features):
    plt.plot(log_alphas, b_coeffs.iloc[:,i], label=col)

plt.legend()
plt.savefig("t6_3B.png")