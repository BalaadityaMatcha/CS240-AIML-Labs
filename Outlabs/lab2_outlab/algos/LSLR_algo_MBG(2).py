import numpy as np
from typing import Callable, Optional, Tuple, List
from functions.func import func
from .optim import LSLROptimiser

# Mini-Batch Gradient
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
        self.n = len(X)
        self.b = 64
        self.iter = 0
        ##

    def lr(self) -> float:
        ## TODO learning rate schedule
        return 0.05 / np.sqrt(1 + self.iter)

    def step(self, params: np.ndarray) -> np.ndarray:
        ## TODO Implement the step method
        self.iter += 1
        B = np.random.choice(self.n, self.b, replace=False)
        
        Xb = self.X[B]
        yb = self.y[B]
        residual = Xb @ params - yb
        grad = (Xb.T @ residual) / self.b
        return params - self.lr() * grad
        # grad = (params @ self.X[B].T - self.y[B]) @ self.X[B]/self.b
        # return (params - self.lr()*grad)
        # grad = np.array([self.stoch_grad(params, i) for i in B])
        # return (params - self.lr() * np.mean(grad, axis = 0))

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
        ## TODO Implement stochastic gradient computation
        return self.X[gamma] * (self.X[gamma].T @ w - self.y[gamma])
        raise NotImplementedError("Implement stoch_grad method for LSLRAlgo1")

