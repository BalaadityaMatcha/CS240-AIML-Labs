import numpy as np
import pandas as pd
import sklearn.linear_model as lm
import sklearn.model_selection as ms
import sklearn

import matplotlib.pyplot as plt

def comp_scat(x, y, col):
    plt.figure(figsize=(8,6))
    plt.scatter(x, y)
    plt.xlabel("y values")
    plt.ylabel(f"{col} values")
    plt.title(f"{col} vs y Comparison")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{col}_comp.png")

def ploot(method, labels, values):
    plt.figure(figsize=(8,6))
    plt.plot(np.log10(alphas), values, marker= 'o')

    plt.xlabel("log10(lambda)")
    plt.ylabel("Coeff Value")
    plt.title(f"{method} Regularization Path")
    plt.legend(labels, bbox_to_anchor=(1.002,1), loc = "upper left")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"coeff_{method}.png")

def hmap(correl, labels):
    plt.figure(figsize=(8,6))
    plt.imshow(correl, cmap="coolwarm",vmin=-1,vmax=1)
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.title("Correlation Heatmap")
    plt.savefig(f"Correlation.png", bbox_inches="tight")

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

alphas = np.logspace(np.log10(1e-3), np.log10(1e4), 20)

df1 = pd.read_csv("train.csv")
X_train = df1.drop(columns="y")
y_train = df1["y"]

df2 = pd.read_csv("test_X.csv")
X_test = df2

labels = X_train.columns
mse = sklearn.metrics.mean_squared_error

# Task 1
# Part 1
beta_ridge = []
beta_lasso = []
mse_ridge = []
mse_lasso = []
for alpha in alphas:
    beta_ridge.append(ridge(X_train, y_train, alpha))
    beta_lasso.append(lasso(X_train, y_train, alpha))
    model = lm.Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    mse_ridge.append(mse(y_train, model.predict(X_train)))

    model = lm.Lasso(alpha=alpha)
    model.fit(X_train, y_train)
    mse_lasso.append(mse(y_train, model.predict(X_train)))

# idx_rid, val_rid = min(enumerate(mse_ridge), key=lambda x: x[1])
# idx_las, val_las = min(enumerate(mse_lasso), key=lambda x: x[1])
# print("Ridge: (Lambda:", alphas[idx_rid],"MSE:", val_rid, ")")
# print("Lasso: (Lambda:", alphas[idx_las],"MSE:", val_las, ")")
    

print()

beta_ridge = np.array(beta_ridge)
beta_lasso = np.array(beta_lasso)

# # Part 2
ploot("Ridge", labels, beta_ridge)
ploot("Lasso", labels, beta_lasso)

# Part 3
correl = df1.corr().values
hmap(correl, labels)


# Task 2
def task2():
    # Part 1
    # # Immeadiate 0: x6
    # comp_scat(y_train, X_train.loc[:, "x6"], "x6")

    # # Part 2
    # ols_coeffs = ols(X_train, y_train)
    # plt.figure(figsize=(8, 6))
    # plt.plot(np.concatenate(([0],np.log10(alphas))), np.vstack((ols_coeffs, beta_ridge)), marker= 'o')

    # plt.xlabel("log10(lambda)")
    # plt.ylabel("Coeff Value")
    # plt.title(f"Ridge Regularization Path(0)")
    # plt.legend(labels, bbox_to_anchor=(1.05,1), loc = "upper left")
    # plt.grid(True, alpha=0.3)
    # plt.savefig(f"coeff_Ridge(0).png")

    # Part 3
    # High var = x8
    low = (np.abs(X_train) < 0.1).sum(axis=0)
    print(low)
    low = (np.abs(X_train) < 0.06).sum(axis=0)
    print(low)

    # plt.figure(figsize=(8,6))
    # plt.scatter(X_train["x2"], X_train["x7"])
    # plt.xlabel("x2")
    # plt.ylabel("x7")
    # plt.title(f"x2vsx7")
    # plt.grid(True, alpha=0.3)
    # plt.savefig("x27.png")

    
# task2()
def check():
    # Model without x2
    mse_ridge_2 = []
    mse_lasso_2 = []
    X_train_2 = X_train.drop(columns="x2")

    for alpha in alphas:
        model = lm.Ridge(alpha=alpha)
        model.fit(X_train_2, y_train)
        mse_ridge_2.append(mse(y_train, model.predict(X_train_2)))

        model = lm.Lasso(alpha=alpha)
        model.fit(X_train_2, y_train)
        mse_lasso_2.append(mse(y_train, model.predict(X_train_2)))

    idx_rid, val_rid = min(enumerate(mse_ridge_2), key=lambda x: x[1])
    idx_las, val_las = min(enumerate(mse_lasso_2), key=lambda x: x[1])
    print("Ridge: (Lambda:", alphas[idx_rid],"MSE:", val_rid, ")")
    print("Lasso: (Lambda:", alphas[idx_las],"MSE:", val_las, ")")


    # Model without x3
    mse_ridge_3 = []
    mse_lasso_3 = []
    X_train_3 = X_train.drop(columns="x3")

    for alpha in alphas:
        model = lm.Ridge(alpha=alpha)
        model.fit(X_train_3, y_train)
        mse_ridge_3.append(mse(y_train, model.predict(X_train_3)))

        model = lm.Lasso(alpha=alpha)
        model.fit(X_train_3, y_train)
        mse_lasso_3.append(mse(y_train, model.predict(X_train_3)))

    idx_rid, val_rid = min(enumerate(mse_ridge_3), key=lambda x: x[1])
    idx_las, val_las = min(enumerate(mse_lasso_3), key=lambda x: x[1])

    # Check 1
    print("Ridge: (Lambda:", alphas[idx_rid],"MSE:", val_rid, ")")
    print("Lasso: (Lambda:", alphas[idx_las],"MSE:", val_las, ")")

    # Model without x4
    mse_ridge_2 = []
    mse_lasso_2 = []
    X_train_2 = X_train.drop(columns="x4")

    for alpha in alphas:
        model = lm.Ridge(alpha=alpha)
        model.fit(X_train_2, y_train)
        mse_ridge_2.append(mse(y_train, model.predict(X_train_2)))

        model = lm.Lasso(alpha=alpha)
        model.fit(X_train_2, y_train)
        mse_lasso_2.append(mse(y_train, model.predict(X_train_2)))

    idx_rid, val_rid = min(enumerate(mse_ridge_2), key=lambda x: x[1])
    idx_las, val_las = min(enumerate(mse_lasso_2), key=lambda x: x[1])
    print("Ridge: (Lambda:", alphas[idx_rid],"MSE:", val_rid, ")")
    print("Lasso: (Lambda:", alphas[idx_las],"MSE:", val_las, ")")


    # Model without x5
    mse_ridge_3 = []
    mse_lasso_3 = []
    X_train_3 = X_train.drop(columns="x5")

    for alpha in alphas:
        model = lm.Ridge(alpha=alpha)
        model.fit(X_train_3, y_train)
        mse_ridge_3.append(mse(y_train, model.predict(X_train_3)))

        model = lm.Lasso(alpha=alpha)
        model.fit(X_train_3, y_train)
        mse_lasso_3.append(mse(y_train, model.predict(X_train_3)))

    idx_rid, val_rid = min(enumerate(mse_ridge_3), key=lambda x: x[1])
    idx_las, val_las = min(enumerate(mse_lasso_3), key=lambda x: x[1])

    # Check 2
    print("Ridge: (Lambda:", alphas[idx_rid],"MSE:", val_rid, ")")
    print("Lasso: (Lambda:", alphas[idx_las],"MSE:", val_las, ")")

    # Model without x7
    mse_ridge_2 = []
    mse_lasso_2 = []
    X_train_2 = X_train.drop(columns="x7")

    for alpha in alphas:
        model = lm.Ridge(alpha=alpha)
        model.fit(X_train_2, y_train)
        mse_ridge_2.append(mse(y_train, model.predict(X_train_2)))

        model = lm.Lasso(alpha=alpha)
        model.fit(X_train_2, y_train)
        mse_lasso_2.append(mse(y_train, model.predict(X_train_2)))

    idx_rid, val_rid = min(enumerate(mse_ridge_2), key=lambda x: x[1])
    idx_las, val_las = min(enumerate(mse_lasso_2), key=lambda x: x[1])
    print("Ridge: (Lambda:", alphas[idx_rid],"MSE:", val_rid, ")")
    print("Lasso: (Lambda:", alphas[idx_las],"MSE:", val_las, ")")

check()
for i in range(1,9):
    comp_scat(X_train[f"x{i}"], y_train, f"x{i}")
