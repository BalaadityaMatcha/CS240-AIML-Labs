import numpy as np

data = np.loadtxt("data.csv", np.float64, delimiter=",", skiprows=1)
X = data[:, :-1]
y = data[:,-1]

def tp(y_pred, y_true):
    return np.sum(y_pred == 1 and y_true == 1)

def fp(y_pred, y_true):
    return np.sum(y_pred == 1 and y_true == 0)

def fn(y_pred, y_true):
    return np.sum(y_pred == 0 and y_true == 1)

def precision(tp, fp):
    return tp/(tp + fp)

def recall(tp, fn):
    return tp/(tp + fn)

def f1_score(precision, recall):
    return 2/(1/precision + 1/recall)

