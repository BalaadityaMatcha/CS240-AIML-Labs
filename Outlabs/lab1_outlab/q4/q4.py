import numpy as np
import pandas as pd
import sklearn.linear_model as lm
import sklearn.model_selection as ms
import sklearn

import matplotlib.pyplot as plt


def ploot(method, csv, labels, values):
    plt.figure(figsize=(16,8))
    plt.plot(np.log10(alphas), values, marker= 'o')

    plt.xlabel("log10(lambda)")
    plt.ylabel("Coeff Value")
    plt.title(f"{method} Regularization Path")
    plt.legend(labels, bbox_to_anchor=(1.05,1), loc = "upper left")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{csv}_coeff_{method}.png")

def hmap(correl, labels,csv):
    plt.figure()
    plt.imshow(correl, cmap="coolwarm",vmin=-1,vmax=1)
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.title("Correlation Heatmap")
    plt.savefig(f"{csv}.png")

def ols(X_train, y_train):
    model = lm.LinearRegression()
    model.fit(X_train, y_train)
    coeffs = model.coef_
    return coeffs

def ridge(X_train, y_train, alpha):
    model = lm.Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    coeffs = model.coef_
    return coeffs

def lasso(X_train, y_train, alpha):
    model = lm.Lasso(alpha=alpha)
    model.fit(X_train, y_train)
    coeffs = model.coef_
    return coeffs

datasets = ["gene_features", "housing_features", "sensor_features"]

# alphas = np.logspace(np.log10(0.003), np.log10(100), 20)
alphas = [0.003, 0.01, 0.1, 1, 30, 100]

# def tasks(csv):
#     # task 1
#     df = pd.read_csv(f"{csv}.csv")
#     data = df.drop(columns="target")
#     y = df["target"]

#     # correl = data.corr().values
#     labels = data.columns

#     # hmap(correl, labels, csv)

#     X_train, X_test, y_train, y_test = ms.train_test_split(
#         data, y, test_size=0.2, shuffle=True, random_state=42
#     )

#     # beta_ols = ols(X_train, y_train)
#     # beta_ridge = []
#     # beta_lasso = []
#     # for alpha in alphas:
#     #     beta_ridge.append(ridge(X_train, y_train, alpha))
#     #     beta_lasso.append(lasso(X_train, y_train, alpha))

#     # beta_lasso = np.array(beta_lasso)
#     # beta_ols = np.array(beta_ols)
#     # beta_ridge = np.array(beta_ridge)

#     # ols_y = X_test.values @ (beta_ols.T)
#     # ridge_y = X_test.values @ (beta_ridge.T)
#     # lasso_y = X_test.values @ (beta_lasso.T)

#     # plt.figure(figsize=(10,8))
#     # plt.plot(np.log10(alphas), beta_ridge, marker= 'o')

#     # ploot("Ridge", csv, labels, beta_ridge)
#     # ploot("Lasso", csv, labels, beta_lasso)

#     # mse = sklearn.metrics.mean_squared_error
#     # ols_mse = mse(y_test, ols_y)
#     # ridge_mse = [
#     #     mse(y_test, ridge_y[:, i]) for i in range(len(alphas))    
#     # ]
#     # lasso_mse = [
#     #     mse(y_test, lasso_y[:, i]) for i in range(len(alphas))
#     # ]

#     # r2 = sklearn.metrics.r2_score
#     # ols_r2 = r2(y_test, ols_y)
#     # ridge_r2 = [
#     #     r2(y_test, ridge_y[:, i]) for i in range(len(alphas))    
#     # ]
#     # lasso_r2 = [
#     #     r2(y_test, lasso_y[:, i]) for i in range(len(alphas))
#     # ]

#     # # Case A
#     # if(csv == datasets[1]):
#     #     # 1
#     #     print("OLS:", ols_mse)

#     #     idx, val = min(enumerate(ridge_mse), key=lambda x: x[1])
#     #     print(alphas[idx], val)
#     #     idx, val = min(enumerate(lasso_mse), key=lambda x: x[1])
#     #     print(alphas[idx], val)

#     #     # 2
#     #     print("Lasso Coeffs:")
#     #     print(beta_lasso[-4])
#     #     print()

#     #     print("OLS:",beta_ols[2],beta_ols[4])


#     # Case C - P4
#     mse = sklearn.metrics.mean_squared_error
#     if csv == datasets[2]:
#         alphas = [0.003, 0.01, 0.1, 1, 30, 100]
#         model_r = lm.RidgeCV(alphas=alphas,cv=5)
#         model_r.fit(X_train, y_train)
#         mse_1 = mse(y_test, model_r.predict(X_test))
#         print("Ridge MSE:", mse_1)

#         model_L = lm.LassoCV(
#             alphas=alphas,
#             cv=5,
#             max_iter=10000,
#             random_state=42
#         )
#         model_L.fit(X_train, y_train)
#         coeff = np.array(model_L.coef_)

#         drop_idx = np.where(np.abs(coeff) < 1e-3)[0]
#         drop_cols = X_train.columns[drop_idx]
#         X_train_1 = X_train.drop(columns=drop_cols)
#         X_test_1 = X_test.drop(columns=drop_cols)

#         model_R = lm.RidgeCV(alphas=alphas,cv=5)
#         model_R.fit(X_train_1, y_train)
#         coeff_new = model_R.coef_

#         mse_2 = mse(y_test, model_R.predict(X_test_1))
#         print("Hybrid MSE:", mse_2)

#         # Ridge MSE: 19.867296122639665
#         # Hybrid MSE: 19.68802000320997


# tasks(datasets[2])


# Q4, Task 2, Case A, Part 3

# Stress Training 1
df = pd.read_csv(f"{datasets[1]}.csv")
data = df.drop(columns="target")
rng = np.random.default_rng(42)
y = df["target"].copy()
sigma = 0.3 * np.std(y)
y += rng.normal(0, sigma, size=len(y))

# correl = data.corr().values
labels = data.columns

# hmap(correl, labels, csv)

X_train, X_test, y_train, y_test = ms.train_test_split(
    data, y, test_size=0.2, shuffle=True, random_state=42
)

def q4t2cap3(X_train, y_train, X_test, y_test):
    mse = sklearn.metrics.mean_squared_error

    model = lm.LinearRegression()
    model.fit(X_train, y_train)

    mse_ols = mse(y_test, model.predict(X_test))
    mse_rid = []
    mse_las = []
    for alpha in alphas:
        model = lm.Ridge(alpha=alpha)
        model.fit(X_train, y_train)
        mse_rid.append(mse(y_test, model.predict(X_test)))

        model = lm.Lasso(alpha=alpha)
        model.fit(X_train, y_train)
        mse_las.append(mse(y_test, model.predict(X_test)))

    idx_rid, val_rid = min(enumerate(mse_rid), key=lambda x: x[1])
    idx_las, val_las = min(enumerate(mse_las), key=lambda x: x[1])
    print("OLS:", mse_ols)
    print("Ridge: (Lambda:", alphas[idx_rid],"MSE:", val_rid, ")")
    print("Lasso: (Lambda:", alphas[idx_las],"MSE:", val_las, ")")

q4t2cap3(X_train, y_train, X_test, y_test)

print()
# Stress Training 2
y_clean = df["target"].copy()

X_train_full, X_test, y_train_full, y_test = ms.train_test_split(
    data, y_clean, test_size=0.2, shuffle=True, random_state=42
)

X_train = X_train_full.sample(n=30, random_state=42)
y_train = y_train_full.loc[X_train.index]

q4t2cap3(X_train, y_train, X_test, y_test)