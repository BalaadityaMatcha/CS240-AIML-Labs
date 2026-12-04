import numpy as np
from typing import Callable, Optional, Tuple, List
from functions.func import func
from .optim import LSLROptimiser

# Stochastic Variance Reduced Gradient (SVRG)
class LSLRAlgo3(LSLROptimiser):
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
        self.n = len(X)
        self.epoch = 0
        self.max_iter = self.n
        self.w_ = None
        self.fgw_ = None

        XTX = X.T @ X / self.n
        eigenvalues = np.linalg.eigvalsh(XTX)
        self.L = max(eigenvalues[-1], 1e-8)
        ##


    def lr(self) -> float:
        ## TODO learning rate schedule
        return min(0.01, 1/self.L)
    
    def step(self, params: np.ndarray) -> np.ndarray:
        ## TODO Implement the step method
        self.w_ = params.copy()
        self.fgw_ = self.full_grad(self.w_)
        w_in = params.copy()
        for _ in range(self.max_iter):
            gamma = np.random.randint(self.n)
            # grad = self.stoch_grad(w_in, gamma) - self.stoch_grad(self.w_, gamma) + self.fgw_
            grad = self.X[gamma] * (self.X[gamma] @ (w_in - self.w_)) + self.fgw_
            w_in -= self.lr() * grad
        
        self.epoch += 1
        return w_in
        raise NotImplementedError("Implement step method for LSLRAlgo3")
    def eval_lslr(self, w: np.ndarray) -> float:
        ## TODO Evaluate LSLR objective: (1/n)||Xw - y||^2
        residuals = self.X @ w - self.y
        return 0.5 * np.mean(residuals ** 2)
        raise NotImplementedError("Implement eval_lslr method for LSLRAlgo3")
    def full_grad(self, w: np.ndarray) -> np.ndarray:
        ## TODO 
        residuals = self.X @ w - self.y
        return (self.X.T @ residuals) / self.n
        raise NotImplementedError("Implement full_grad method for LSLRAlgo3")
    def stoch_grad(self, w: np.ndarray, gamma: int) -> np.ndarray:
        """
        Compute stochastic gradient G(w, γ) = e_γ * (∇f(w))_γ
        Returns a sparse vector with only the γ-th component non-zero.
        """
        ## TODO Implement stochastic gradient computation
        return self.X[gamma] * (self.X[gamma] @ w - self.y[gamma])
        raise NotImplementedError("Implement stoch_grad method for LSLRAlgo3")

