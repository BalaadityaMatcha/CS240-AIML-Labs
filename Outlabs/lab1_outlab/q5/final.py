import numpy as np
import pandas as pd
import sklearn.linear_model as lm
import sklearn.model_selection as ms
import sklearn.metrics as metrics
import matplotlib.pyplot as plt

# ----------------------------------------------------
# 1. Load data
# ----------------------------------------------------
train_df = pd.read_csv("q5_train.csv")
test_df  = pd.read_csv("q5_test.csv")

# Split X and y
X_train = train_df.drop(columns="y")
y_train = train_df["y"]

# ----------------------------------------------------
# 2. Feature selection (Task 6 decision)
# ----------------------------------------------------
# Based on Tasks 1–5 analysis:
# Keep strong, stable features
selected_features = ["x2", "x4", "x5", "x7"]

X_train_sel = X_train[selected_features]
X_test_sel  = test_df[selected_features]


# ----------------------------------------------------
# 3. Cross-validated LASSO (final model)
# ----------------------------------------------------
alphas = np.logspace(-4, 2, 100)

lasso_cv = lm.LassoCV(
    alphas=alphas,
    cv=5,
    max_iter=10000,
    random_state=42
)

lasso_cv.fit(X_train_sel, y_train)

# ----------------------------------------------------
# 4. Predict on test set
# ----------------------------------------------------
y_pred = lasso_cv.predict(X_test_sel)

# ----------------------------------------------------
# 5. Create submission CSV
# ----------------------------------------------------
submission = pd.DataFrame({
    "Id": np.arange(len(y_pred)),  # must be 0 to 499
    "y": y_pred
})

submission.to_csv("submission.csv", index=False)

# ----------------------------------------------------
# 6. Sanity checks (optional but recommended)
# ----------------------------------------------------
print("Chosen lambda:", lasso_cv.alpha_)
print("Coefficients:")
print(pd.Series(lasso_cv.coef_, index=selected_features))

print("\nSubmission preview:")
print(submission.head())

print("\nSubmission shape:", submission.shape)
