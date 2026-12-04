import numpy as np

x_data = np.random.randint(0,100,(11,10))
y_data = np.random.randint(0,10,(11,))    
print(x_data.shape, y_data.shape)

# X = np.c_[np.ones((1000,)), x_data]
# # beta = (XTX)-1.XT.y
# beta = np.linalg.pinv(X) @ y_data

# x_test = np.random.randint(0,100,(50,1000))
# y_test = np.random.randint(0,10,(50,))
# X1 = np.c_[np.ones((50,)), x_test]
# y_pred = X1 @ beta

# mse = np.mean((y_pred - y_test)**2)


# # Polynomial

# x_train = np.random.randint(0,1000,(1000,))
# y_train = np.random.randint(0,10,(1000,))  

# X = np.ones((1000,))
# m = 4
# for i in range(m):
#     X = np.c_[X, x_train**(i+1)]

# beta = np.linalg.pinv(X) @ y_data

# x_test = np.random.randint(0,100,(50,))
# y_test = np.random.randint(0,10,(50,))

# X1 = np.ones((50,))
# for i in range(m):
#     X1 = np.c_[X1, x_test**(i+1)]

# y_pred = X1 @ beta

# mse = np.mean((y_pred - y_test)**2)




def kfold_cv(x, y, degree, k=5):
    n = len(x)
    idx = np.random.permutation(n)
    folds = np.array_split(idx, k)

    print(folds)
    errors = []

    for i in range(k):
        val_idx = folds[i]
        train_idx = np.hstack([folds[j] for j in range(k) if j != i])

        x_train, y_train = x[train_idx], y[train_idx]
        x_val, y_val = x[val_idx], y[val_idx]

        # X_train = poly_design(x_train, degree)
        # X_val   = poly_design(x_val, degree)

        # beta = OLS(X_train, y_train)
        # y_pred = X_val @ beta

        errors.append(i)

    return np.mean(errors)


kfold_cv(x_data, y_data, 4, k=5)

