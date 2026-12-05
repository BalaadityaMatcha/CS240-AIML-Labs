# CS240 – AIML Lab

My work for the course CS240 AI/ML lab: in-labs, out-labs and the midsem.

## Folders

- `Inlabs/` – in-lab tasks, `lab0` to `lab11`
- `Outlabs/` – out-lab tasks, `lab1_outlab` to `lab11_outlab`
- `Midsem/` – midsem questions `q1`–`q3`, solutions in `soln/`, and lab 0 / lab 5 copies in `reference/`

Each lab has its problem statement PDF next to the code.

## In-labs

| Lab | Topic |
|---|---|
| lab0 | Python, NumPy and pandas warm-up |
| lab1 | Least squares regression, polynomial features, k-fold CV |
| lab2 | Ridge regression, gradient descent |
| lab3 | Least-squares classifier, logistic regression |
| lab4 | Weighted logistic regression, one-vs-rest, classification metrics |
| lab5 | LDA and logistic regression (q1), CART regression tree (q2) |
| lab6 | SVMs: kernel SVM, QP SVM with cvxopt, SVR |
| lab7 | SVM and a feed-forward neural network from scratch |
| lab8 | PyTorch basics: tensors, autograd, FCNN, training loops |
| lab9 | 1D CNN for time-series signals |
| lab10 | RNNs and RNN with attention |
| lab11 | Model debugging and attention masks |

## Out-labs

| Lab | Topic |
|---|---|
| lab1_outlab | Ridge and Lasso regression |
| lab2_outlab | Ridge with CV, optimisers (Heavy Ball, Coordinate Descent, SVRG) |
| lab3_outlab | Multiclass classification: one-vs-one, softmax regression |
| lab4_outlab | Importance sampling |
| lab5_outlab | Regression tree |
| lab6_outlab | Weighted kernel ridge regression |
| lab7_outlab | Feed-forward network vs mixture of experts |
| lab8_outlab | Convolution and pooling in NumPy |
| lab9_outlab | Sequence models: RNN, transformer, conv transformer |
| lab10_outlab | Q-learning |
| lab11_outlab | Ensembles: KNORA-U, stacking |

## Setup

Python 3 with `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy`, `seaborn` and `cvxopt`.
PyTorch is needed for in-labs 8–11 and outlab 9.

Run each script from its own folder, for example:

```
cd Inlabs/lab6/q1
python main.py
```

Many labs also have a `debug_check.py` or `autograder.py` to test the solution.

## Notes

- `*_soln` / `*_solutions` folders hold the solutions; `template_*` folders hold the starting code.
- In `lab4_outlab/q4`, the training and testing csvs are not included as their sizes exceeded GitHub limits.
