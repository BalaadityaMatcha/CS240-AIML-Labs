import numpy as np
from cvxopt import matrix, solvers

solvers.options['show_progress'] = False


class QPSVR:

    def __init__(self, C=1.0, epsilon=0.1, gamma=0.5):
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma

        self.alpha = None
        self.alpha_star = None

        self.X = None
        self.y = None

    # =========================================================
    # RBF Kernel (same as your Q1/Q2)
    # =========================================================
    def kernel(self, X, Z):
        N1, D = X.shape
        N2, D = Z.shape

        dis = np.sum((X.reshape((N1,1,D)) - Z.reshape(1,N2,D))**2, axis=2)
        return np.exp(np.clip(-self.gamma * dis, -500, 500))

    # =========================================================
    # Train using QP
    # =========================================================
    def fit(self, X, y):

        self.X = X
        self.y = y.astype(float)

        n = X.shape[0]

        # ---------------------------------------
        # Kernel matrix
        # ---------------------------------------
        K = self.kernel(X, X)

        # ---------------------------------------
        # Build QP matrices
        # Variables: [α , α*]
        # size = 2n
        # ---------------------------------------

        P_top = np.hstack([K, -K])
        P_bottom = np.hstack([-K, K])
        P = np.vstack([P_top, P_bottom])

        P = matrix(P)

        # ---------------------------------------
        # q vector
        # ---------------------------------------

        q = np.hstack([
            self.epsilon * np.ones(n) - y,
            self.epsilon * np.ones(n) + y
        ])

        q = matrix(q)

        # ---------------------------------------
        # Box constraints
        # 0 ≤ α_i , α*_i ≤ C
        # ---------------------------------------

        G = np.vstack([
            np.eye(2*n),
            -np.eye(2*n)
        ])

        h = np.hstack([
            self.C * np.ones(2*n),
            np.zeros(2*n)
        ])

        G = matrix(G)
        h = matrix(h)

        # ---------------------------------------
        # Equality constraint
        # Σ (α_i - α*_i) = 0
        # ---------------------------------------

        A = np.hstack([np.ones(n), -np.ones(n)]).reshape(1,-1)
        A = matrix(A, tc='d')

        b = matrix(0.0)

        # ---------------------------------------
        # Solve QP
        # ---------------------------------------

        sol = solvers.qp(P, q, G, h, A, b)

        sol = np.array(sol['x']).flatten()

        self.alpha = sol[:n]
        self.alpha_star = sol[n:]

        return self

    # =========================================================
    # Prediction
    # =========================================================
    def project(self, X):

        coeff = self.alpha - self.alpha_star

        K = self.kernel(self.X, X)

        return coeff @ K

    def predict(self, X):
        return self.project(X)