import numpy as np
from typing import Callable, Optional, Tuple, List
from functions.func import func
from .optim import LSLROptimiser

# Heavy Ball
class LSLRAlgo1(LSLROptimiser):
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
        
        XTX = X.T @ X / self.n
        eigenvalues = np.linalg.eigvalsh(XTX)
        self.L = max(eigenvalues[-1], 1e-8)
        self.mu = max(eigenvalues[0], 1e-10)
        # ratio
        self.ratio = self.L / self.mu
        # Polyak's formula
        sqrt_ratio = np.sqrt(self.ratio)
        self.b = ((sqrt_ratio - 1) / (sqrt_ratio + 1)) ** 2
        # Momentum velocity
        self.v = np.zeros(self.d)
        ##


    def lr(self) -> float:
        ## TODO learning rate schedule
        return 4.0 / ((np.sqrt(self.L) + np.sqrt(self.mu)) ** 2)
    
    def step(self, params: np.ndarray) -> np.ndarray:
        ## TODO Implement the step method
        self.iter += 1
        grad = self.full_grad(params)
        self.v = self.b * self.v + grad
        return params - self.lr() * self.v
    
        raise NotImplementedError("Implement step method for LSLRAlgo1")
    def eval_lslr(self, w: np.ndarray) -> float:
        ## TODO Evaluate LSLR objective: (1/n)||Xw - y||^2
        residuals = self.X @ w - self.y
        return 0.5 * np.mean(residuals ** 2)
        raise NotImplementedError("Implement eval_lslr method for LSLRAlgo1")
    def full_grad(self, w: np.ndarray) -> np.ndarray:
        ## TODO 
        residuals = self.X @ w - self.y
        return (self.X.T @ residuals) / self.n
        raise NotImplementedError("Implement full_grad method for LSLRAlgo1")
    def stoch_grad(self, w: np.ndarray, gamma: int) -> np.ndarray:
        """
        Compute stochastic gradient G(w, γ) = e_γ * (∇f(w))_γ
        Returns a sparse vector with only the γ-th component non-zero.
        """
        ## TODO Implement stochastic gradient computation
        return self.X[gamma] * (self.X[gamma] @ w - self.y[gamma])
        raise NotImplementedError("Implement stoch_grad method for LSLRAlgo1")

