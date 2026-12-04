import numpy as np
import matplotlib.pyplot as plt

from qp import QPSVR


# =========================================================
# Generate dataset
# =========================================================
def load_data():

    np.random.seed(42)

    n = 100
    X = np.random.uniform(-3, 3, size=(n, 1))

    noise = np.random.normal(0, 0.1, size=n)
    y = np.sin(X[:, 0]) + noise

    return X, y


# =========================================================
# Evaluation
# =========================================================
def evaluate_model(model, X, y, name="SVR"):

    preds = model.predict(X)

    # regression metrics
    mse = np.mean((preds - y) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(preds - y))

    # classification-style accuracy (sign comparison)
    preds_sign = np.sign(preds)
    y_sign = np.sign(y)

    accuracy = np.mean(preds_sign == y_sign)
    error = 1 - accuracy

    print(f"\n{name} Results")
    print("-" * (len(name) + 8))

    print(f"Accuracy           : {accuracy:.3f}")
    print(f"Misclassification  : {error:.3f}")

    print(f"MSE                : {mse:.4f}")
    print(f"RMSE               : {rmse:.4f}")
    print(f"MAE                : {mae:.4f}")

    sv = np.abs(model.alpha - model.alpha_star) > 1e-5
    print(f"Support Vectors    : {np.sum(sv)}")

# =========================================================
# Plot regression result
# =========================================================
def plot_result(model, X, y):

    X_plot = np.linspace(-3, 3, 400).reshape(-1, 1)

    pred = model.predict(X_plot)
    y_true = np.sin(X_plot)

    plt.scatter(X[:,0], y, label="Training data")

    plt.plot(X_plot, y_true, label="True sin(x)")
    plt.plot(X_plot, pred, label="SVR prediction")

    # epsilon tube
    plt.plot(X_plot, pred + model.epsilon, "--")
    plt.plot(X_plot, pred - model.epsilon, "--")

    # support vectors
    sv = np.abs(model.alpha - model.alpha_star) > 1e-5
    plt.scatter(
        X[sv,0],
        y[sv],
        s=120,
        facecolors='none',
        edgecolors='red',
        linewidths=2,
        label="Support Vectors"
    )

    plt.title("SVR with RBF Kernel")
    plt.legend()


# =========================================================
# Train model
# =========================================================
def train_svr(X, y):

    svr = QPSVR(
        C=3.0,
        epsilon=0.1,
        gamma=1.0
    )

    print("Training SVR...")
    svr.fit(X, y)

    return svr


# =========================================================
# Main
# =========================================================
def main():

    X, y = load_data()

    model = train_svr(X, y)

    evaluate_model(model, X, y)

    plt.figure(figsize=(8,5))
    plot_result(model, X, y)
    plt.show()


if __name__ == "__main__":
    main()