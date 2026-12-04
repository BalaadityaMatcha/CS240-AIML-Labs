import numpy as np


class SMO_SVM:
    """
    Support Vector Machine trained using Sequential Minimal Optimization (SMO).

    Complete the TODO sections.
    """

    def __init__(self, C=1.0, gamma=0.5, tol=1e-3, max_passes=5):
        self.C = C
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes

        # model parameters
        self.alpha = None

        # training data
        self.X = None
        self.y = None

        # kernel matrix
        self.K = None

        # error cache
        self.errors = None

    # =========================================================
    # RBF Kernel
    # =========================================================
    def kernel(self, X, Z):
        """
        TODO:
        Compute the RBF kernel matrix

            K(x,z) = exp(-gamma ||x - z||^2)

        Hint:
            Use vectorized distance computation.
        """
        N1, D = X.shape
        N2, D = Z.shape
        dis = np.sum((X.reshape((N1, 1, D)) - Z.reshape(1, N2, D))**2, axis=2)
        return np.exp(np.clip(dis * (-self.gamma), -500, 500))
        pass

    # =========================================================
    # Decision function
    # =========================================================
    def decision_function(self, i):
        """
        TODO:
        Compute f(x_i) = sum_j alpha_j y_j K(x_j, x_i)
        """
        D = self.X.shape[1]
        coeff = self.alpha * self.y
        return np.sum(coeff * self.K[:, i])
        pass

    # =========================================================
    # Select second multiplier (Platt heuristic)
    # =========================================================
    def select_j(self, i, Ei):
        """
        TODO:
        Choose j ≠ i that maximizes |Ei - Ej|.

        Steps:
        1. Consider non-bound multipliers (0 < alpha < C).
        2. Choose index maximizing |Ei - Ej|.
        3. If none found, choose random j ≠ i.
        """
        alpha = self.alpha
        nbms = np.where((alpha < self.C) & (alpha > 0), 1, 0)
        ers = np.abs(self.errors - Ei)
        if np.sum(nbms):
            j = np.argmax(ers * nbms)
            if j != i:
                return j
            else:
                n = len(alpha)
                prob = np.ones(n)/(n-1)
                prob[i] = 0
                return np.random.choice(n,p=prob)
        else:
            if np.max(ers) > 1e-10:
                return np.argmax(ers)
            else:
                n = len(alpha)
                prob = np.ones(n)/(n-1)
                prob[i] = 0
                return np.random.choice(n,p=prob)
        pass

    # =========================================================
    # Training using SMO
    # =========================================================
    def fit(self, X, y):
        self.X = X
        self.y = y.astype(float)

        n = X.shape[0]

        # TODO: initialize multipliers
        self.alpha = np.zeros(n)

        # TODO: compute kernel matrix
        self.K = self.kernel(X, X)

        # TODO: initialize error cache
        # hint: initial f(x)=0 ⇒ E_i = -y_i
        self.errors = -self.y

        passes = 0

        while passes < self.max_passes:
            num_changed = 0

            for i in range(n):

                # TODO: read error Ei
                Ei = self.errors[i]

                # =================================================
                # TODO: Check KKT violation
                # =================================================
                violates = (((y[i]*Ei < - self.tol) & (self.alpha[i] < self.C)) | ((y[i]*Ei > self.tol) & (self.alpha[i] > 0)))

                if not violates:
                    continue

                # TODO: select j
                j = self.select_j(i, Ei)

                # TODO: compute Ej
                Ej = self.decision_function(j) - y[j]

                ai_old = self.alpha[i]
                aj_old = self.alpha[j]

                # =============================================
                # TODO: compute bounds L and H
                # =============================================
                s = y[i]*y[j]
                L, H = max(0, aj_old + s*(ai_old) - 0.5 * (1 + s) * self.C), min(self.C, self.C + aj_old + s*(ai_old) - 0.5 * (1 + s) * self.C)
                if L == H:
                    continue

                # =============================================
                # TODO: compute eta (curvature)
                # =============================================
                eta = (self.K[i, i] + self.K[j, j] - 2 * self.K[i, j])
                if eta <= 0:
                    continue

                # =============================================
                # TODO: update alpha_j and clip to [L,H]
                # =============================================
                aj_new = aj_old + self.y[j] * (Ei - Ej) / eta
                aj_new_cl = np.clip(aj_new, L, H)
                self.alpha[j] = aj_new_cl
                
                # TODO: check if change is significant
                changed = abs(aj_old - aj_new_cl) > 1e-5
                if not changed:
                    continue

                # =============================================
                # TODO: update alpha_i
                # =============================================
                ai_new = ai_old + s*(aj_old - aj_new_cl)
                self.alpha[i] = ai_new
                # =============================================
                # TODO: update error cache efficiently
                # =============================================
                self.errors += y[i]*(ai_new - ai_old)*self.K[i,:].squeeze() + y[j]*(aj_new_cl - aj_old)*self.K[j,:].squeeze()
                num_changed += 1

            if num_changed == 0:
                passes += 1
            else:
                passes = 0

        return self

    # =========================================================
    # Prediction
    # =========================================================
    def project(self, X):
        """
        TODO:
        Compute decision values for new inputs:

            f(x) = sum_i alpha_i y_i K(x_i, x)
        """
        N, D = X.shape
        coeffs = self.alpha * self.y
        kern = self.kernel(self.X, X)
        return coeffs @ kern
        pass

    def predict(self, X):
        """
        TODO:
        Compute predicted labels for new inputs:
        """
        preds = self.project(X)
        return np.where(preds >= 0, 1, -1)
        pass