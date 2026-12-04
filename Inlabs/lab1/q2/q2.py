# do not modify the imports below
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Polynomial regression implementations
# ============================================================

def poly_features(x, degree):
    """
    x : (N,)
    degree: int

    Returns Phi : (N, degree+1)
        Phi[i] = [1, x_i, x_i^2, ..., x_i^degree]
    """
    # TODO
    phi = np.ones((len(x),))
    for i in range(degree):
        phi = np.c_[phi, x**(i+1)]
    
    return phi
    raise NotImplementedError

def fit_ols(Phi, y):
    """
    Phi : (N, p+1)
    y   : (N,)

    Returns w : (p+1,)
    """
    # TODO
    return np.linalg.pinv(Phi) @ y
    raise NotImplementedError


def predict(x, degree, w):
    """
    x : (N, )
    degree: int
    w : (degree+1,)

    Returns y_hat : (N,)
    """
    # TODO
    return poly_features(x, degree) @ w
    raise NotImplementedError

# ============================================================
# k-fold cross-validation
# ============================================================

def mse(y, y_hat):
    # TODO
    return np.mean((y - y_hat)**2)
    raise NotImplementedError


def k_fold_cv(x, y, degree, k=5):
    """
    x: (N,)
    y: (N,)
    degree: int
    k: int

    Returns avg_val_mse : float
    """
    # TODO:
    avg_mse = 0
    # 1. shuffle data
    rand_idx = np.random.permutation(len(x))
    # 2. split into k folds
    folds = np.array_split(rand_idx, k)
    # 3. train on k-1, validate on 1
    for i in range(k):
        train_idx = np.concatenate(np.delete(folds, i, 0))
        x_train = x[train_idx]
        y_train = y[train_idx]
        x_test = x[folds[i]]
        y_test = y[folds[i]]
        phi = poly_features(x_train, degree)
        w = fit_ols(phi, y_train)
        avg_mse += mse(y_test, predict(x_test, degree, w))

    # 4. return average validation MSE
    return avg_mse/k
    raise NotImplementedError


def evaluate_degrees(x, y, D_max, k=5):
    """
    x : (N,) array
    y : (N,) array
    D_max : int
    k : int

    Returns
        train_mse : list of length D_max
        cv_mse    : list of length D_max
    """
    # TODO:
    # For each d in 1..D_max:
    #   - construct Phi
    #   - fit OLS
    #   - compute training MSE
    #   - compute k-fold CV MSE
    # Store results in lists and return them
    train_mse = []
    cv_mse = []
    for d in range(1,D_max + 1):
        phi = poly_features(x, d)
        w = fit_ols(phi, y)
        y_hat = predict(x, d, w)
        train_mse.append(mse(y,y_hat))
        cv_mse.append(k_fold_cv(x,y,d,k))
    
    return train_mse, cv_mse
    raise NotImplementedError


def select_degree(cv_mse):
    """
    cv_mse : list
    Returns best_degree : int
    """
    # TODO
    idx = np.argmin(np.array(cv_mse))
    return idx + 1
    raise NotImplementedError


def fit_final_model(x, y, degree):
    """
    x : (N,) array
    y : (N,) array
    degree : int

    Returns w : (degree+1,) array
    """
    # TODO
    phi = poly_features(x, degree)
    return fit_ols(phi, y)
    raise NotImplementedError

def plot_errors(train_mse, cv_mse):
    D = len(train_mse)
    plt.plot(range(1, D + 1), train_mse, label="Training MSE")
    plt.plot(range(1, D + 1), cv_mse, label="CV MSE")
    plt.xlabel("Polynomial Degree")
    plt.ylabel("MSE")
    plt.legend()
    plt.show()

# ============================================================
# Data loading
# ============================================================

def load_data():
    """
    Load the train dataset

    Returns
    -------
    X_train, y_train (q2_train.csv)
    """
    # TODO
    data = np.loadtxt("q2_train.csv", skiprows=1, delimiter=",")
    x_train = data[:,0]
    y_train = data[:,1]
    return x_train, y_train
    raise NotImplementedError

# ============================================================
# Main experiment (DO NOT MODIFY, AUTOGRADER TESTS WILL RUN SOME OTHER MAIN)
# ============================================================
if __name__ == "__main__":
    np.random.seed(1234)

    x_train, y_train = load_data()
    D_max = 10
    k = 5

    train_mse, cv_mse = evaluate_degrees(x_train, y_train, D_max, k)

    best_d = select_degree(cv_mse)
    w = fit_final_model(x_train, y_train, best_d)

    print("Optimal degree:", best_d)
    print("Weights:", w)

    plot_errors(train_mse, cv_mse)