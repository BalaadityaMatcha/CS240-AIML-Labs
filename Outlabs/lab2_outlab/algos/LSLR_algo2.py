import numpy as np
from typing import Callable, Optional, Tuple, List
from functions.func import func
from .optim import LSLROptimiser

# Standard Coordinate Descent (Uniform Sampling)
class LSLRAlgo2(LSLROptimiser):
    """
    Gradient Descent for LSLR with optimal learning rate.
    
    Uses η = 1/L where L is the Lipschitz constant (largest eigenvalue of Hessian).
    For f(w) = (1/2n)||Xw - y||^2, Hessian = (1/n) X^T X
    """
    
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        super().__init__(X, y)
        
        ## TODO Use this for any pre-computations you need
        self.X = X
        self.y = y
        self.n, self.d = X.shape
        self.iter = 0
        self.L = np.sum(self.X ** 2, axis=0) / self.n
        self.residual = -self.y.copy()
        ##

    def lr(self) -> float:
        ## TODO learning rate schedule
        return 1 # not used directly but used implicitly(Lipschitz)
    def step(self, params: np.ndarray) -> np.ndarray:
        ## TODO Implement the step method
        self.iter += 1
        gamma = np.random.randint(0, self.d)
        grad_gamma = self.X[:, gamma] @ (self.residual) / self.n
        delta = - grad_gamma / self.L[gamma]
        params_copy = params.copy()
        params_copy[gamma] += delta
        self.residual += self.X[:, gamma] * delta
        return params_copy
    
        raise NotImplementedError("Implement step method for LSLRAlgo2")
    def eval_lslr(self, w: np.ndarray) -> float:
        ## TODO Evaluate LSLR objective: (1/n)||Xw - y||^2
        residuals = self.X @ w - self.y
        return 0.5 * np.mean(residuals ** 2)
        raise NotImplementedError("Implement eval_lslr method for LSLRAlgo2")
    def full_grad(self, w: np.ndarray) -> np.ndarray:
        ## TODO 
        residuals = self.X @ w - self.y
        return (self.X.T @ residuals) / self.n
        raise NotImplementedError("Implement full_grad method for LSLRAlgo2")
    def stoch_grad(self, w: np.ndarray, gamma: int) -> np.ndarray:
        """
        Compute stochastic gradient G(w, γ) = e_γ * (∇f(w))_γ
        Returns a sparse vector with only the γ-th component non-zero.
        """
        ## TODO Implement stochastic gradient computation
        grad_gamma = self.X[:, gamma].T @ (self.X @ w - self.y) / self.n
        g = np.zeros(self.d)
        g[gamma] = self.d * grad_gamma
        return g
        raise NotImplementedError("Implement stoch_grad method for LSLRAlgo2")

