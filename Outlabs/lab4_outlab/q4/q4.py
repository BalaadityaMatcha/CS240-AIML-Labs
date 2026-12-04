"""
q4.py
=====
Task: Implement multi-class generative classifiers trained using

(1) Exact Normalization (Softmax)
(2) Importance Sampling (IS)
(3) Noise Contrastive Estimation (NCE)

Training is performed using mini-batch gradient descent
with on-the-fly sampling where required.

You are expected to fill in the TODOs only.
Do NOT change function signatures.
"""

import numpy as np


# ======================================================
# METRICS
# ======================================================

def tp(y_true, y_pred, cls):
    return np.sum((y_true == y_pred) & (y_true == cls))

def fp(y_true, y_pred, cls):
    return np.sum((y_true != y_pred) & (y_pred == cls))

def fn(y_true, y_pred, cls):
    return np.sum((y_true == cls) & (y_pred != cls))

def accuracy(y_true, y_pred):
    """
    Compute overall classification accuracy.

    Args:
        y_true (np.ndarray): True labels, shape (N,)
        y_pred (np.ndarray): Predicted labels, shape (N,)

    Returns:
        float
    """
    # TODO
    return np.mean(y_true == y_pred)
    pass


def precision(y_true, y_pred, cls):
    """
    Precision for class cls (one-vs-rest).

    Args:
        y_true (np.ndarray): shape (N,)
        y_pred (np.ndarray): shape (N,)
        cls (int)

    Returns:
        float
    """
    # TODO
    top = tp(y_true, y_pred, cls)
    fap = fp(y_true, y_pred, cls)
    return top / (top + fap + 1e-15)
    pass


def recall(y_true, y_pred, cls):
    """
    Recall for class cls (one-vs-rest).

    Args:
        y_true (np.ndarray): shape (N,)
        y_pred (np.ndarray): shape (N,)
        cls (int)

    Returns:
        float
    """
    # TODO
    top = tp(y_true, y_pred, cls)
    fan = fn(y_true, y_pred, cls)
    return top / (top + fan + 1e-15)
    pass


def f1_score(y_true, y_pred, cls):
    """
    F1 score for class cls.

    Args:
        y_true (np.ndarray): shape (N,)
        y_pred (np.ndarray): shape (N,)
        cls (int)

    Returns:
        float
    """
    # TODO
    prec = precision(y_true, y_pred, cls) + 1e-15
    rec = recall(y_true, y_pred, cls) + 1e-15
    return 2/(1/prec + 1/rec)
    pass


# ======================================================
# COMMON UTILITIES
# ======================================================

def sigmoid(z):
    """
    Sigmoid nonlinearity (used in NCE).

    Args:
        z (np.ndarray)

    Returns:
        np.ndarray: same shape as z, values in (0,1)
    """
    # TODO: use np.clip for numerical stability
    return 1 / (1 + np.exp(np.clip(-z, -100, 100)))
    pass


def softmax(scores):
    """
    Numerically stable softmax (row-wise).

    Args:
        scores (np.ndarray): shape (B, K)

    Returns:
        np.ndarray: probabilities, shape (B, K)
    """
    # TODO
    scores -= np.max(scores, axis = 1, keepdims= True)
    exps = np.exp(np.clip(scores, -500, 500))
    den = np.sum(exps, axis = 1, keepdims= True)
    return exps / den
    pass


# ======================================================
# GENERIC SAMPLER INTERFACE
# ======================================================

class Sampler:
    """
    Generic sampler interface.

    Students are encouraged to subclass this class to implement
    any proposal or noise distribution they want.
    """

    def sample(self, num_samples):
        """
        Draw samples from q.

        Args:
            num_samples (int)

        Returns:
            np.ndarray
        """
        raise NotImplementedError

    def prob(self, samples):
        """
        Evaluate q(samples).

        Args:
            samples (np.ndarray)

        Returns:
            np.ndarray: densities, shape (num_samples,)
        """
        raise NotImplementedError


class GaussianSampler(Sampler):
    """
    Example sampler: multivariate Gaussian q(x).
    """

    def __init__(self, mean, cov):
        """
        Args:
            mean (np.ndarray): shape (D,)
            cov (np.ndarray): shape (D, D)
        """
        self.mean = mean
        self.cov = cov

    def sample(self, num_samples):
        """
        Returns:
            np.ndarray: samples, shape (num_samples, D)
        """
        # TODO
        samples = np.random.multivariate_normal(self.mean, self.cov, size=num_samples)
        return samples
        pass

    def prob(self, samples):
        """
        Args:
            samples (np.ndarray): shape (num_samples, D)

        Returns:
            densities (np.ndarray): shape (num_samples,)
        """
        # TODO
        D = samples.shape[1]
        inv_cov = np.linalg.pinv(self.cov)
        det_cov = np.linalg.det(self.cov)
        diff = samples - self.mean
        prob = np.exp(-0.5 * np.sum(diff @ inv_cov * diff, axis=1))

        return prob / np.sqrt((2*np.pi)**D * det_cov)
        pass


class CategoricalSampler(Sampler):
    """
    Example sampler: categorical distribution q(y).
    """

    def __init__(self, probs):
        """
        Args:
            probs (np.ndarray): shape (K,)
        """
        self.probs = probs

    def sample(self, num_samples):
        """
        Returns:
            np.ndarray: sampled labels, shape (num_samples,)
        """
        # TODO
        samples = np.random.choice(np.arange(self.probs.shape[0]),size= num_samples, replace=True, p = self.probs)
        return samples
        pass

    def prob(self, samples):
        """
        Args:
            samples (np.ndarray): shape (num_samples,)

        Returns:
            densities (np.ndarray) : shape (num_samples,)
        """
        # TODO
        return self.probs[samples]
        pass


# ======================================================
# SOFTMAX GENERATIVE CLASSIFIER (EXACT NORMALIZATION)
# ======================================================

class SoftmaxGenerativeClassifier:
    """
    Multi-class generative classifier trained using
    exact normalization (softmax).
    """

    def __init__(self, num_classes, lr=1e-2,
                 batch_size=64, max_epochs=50):
        """
        Args:
            num_classes (int): K
            lr (float)
            batch_size (int)
            max_epochs (int)
        """
        self.K = num_classes
        self.lr = lr
        self.batch_size = batch_size # also referred to as B in a lot of places
        self.max_epochs = max_epochs

        # Discriminative parameters
        self.W = None  # shape (K, D)
        self.b = None  # shape (K,)

        # Recovered generative parameters
        self.mu = None     # shape (K, D)
        self.Sigma = None # shape (D, D)
        self.pi = None    # shape (K,)

    def score(self, X):
        """
        Compute unnormalized scores p(x,y).

        Args:
            X (np.ndarray): shape (B, D)

        Returns:
            np.ndarray: shape (B, K)
        """
        # TODO
        return X @ self.W.T + self.b
        pass

    def gradients(self, X, y):
        """
        Gradients of conditional log-likelihood.

        Args:
            X (np.ndarray): shape (B, D)
            y (np.ndarray): shape (B,)

        Returns:
            tuple W,b
                'W': np.ndarray, shape (K, D)
                'b': np.ndarray, shape (K,)
        """
        # TODO
        B = X.shape[0]
        Y = np.zeros((B, self.K)) # B, K
        for i in range(B):
            Y[i, y[i]] = 1
        Z = X @ self.W.T + self.b # B,K
        P = softmax(Z)
        X_1 = np.c_[X, np.ones(B)]
        return (P - Y).T @ X, np.sum(P - Y, axis=0) # (K,D), (K,)
        pass

    def fit(self, X, y):
        """
        Train using mini-batch gradient descent.

        Args:
            X (np.ndarray): shape (N, D)
            y (np.ndarray): shape (N,)
        """
        # TODO
        N,D = X.shape
        self.W = np.zeros((self.K, D))
        self.b = np.zeros(self.K)
        for _ in range(self.max_epochs):
            idx = np.random.permutation(N)
            X_shuf = X[idx]
            y_shuf = y[idx]
            bs = self.batch_size
            for j in range(int(np.ceil(N/bs))):
                batch_x = X_shuf[j*bs : min((j+1)*bs,N)]
                batch_y = y_shuf[j*bs : min((j+1)*bs,N)]
                grad_W, grad_b = self.gradients(batch_x, batch_y)
                self.W -= self.lr * grad_W
                self.b -= self.lr * grad_b
        pass

    def predict_proba(self, X):
        """
        Compute p(y|x) using exact softmax.

        Args:
            X (np.ndarray): shape (N, D)

        Returns:
            np.ndarray: shape (N, K)
        """
        # TODO
        scores = self.score(X)
        return softmax(scores)
        pass

    def predict(self, X):
        """
        Returns the actual prediction on the basis of predicted probabilities

        Args:
            X (np.ndarray): shape (N, D)

        Returns:
            np.ndarray: shape (N,)
        """
        # TODO 
        # probs = self.predict_proba(X)
        return np.argmax(self.score(X), axis=1)
        pass

    def recover_parameters(self):
        """
        Recover Gaussian parameters from trained W and b.


        Stores the parameters pi_k and Sigma into the class variables, note that self.mu
        will be populated by the main code by this point, so assume that self.mu contains the correct value
        """
        # TODO
        mu = self.mu
        self.Sigma = np.linalg.pinv(self.W) @ mu
        log_pi = self.b + 0.5 * np.sum(self.W * mu, axis=1)
        log_pi -= np.max(log_pi)
        pi = np.exp(log_pi)
        pi = pi / np.sum(pi)

        self.pi = pi
        pass


# ======================================================
# IMPORTANCE SAMPLING CLASSIFIER
# ======================================================

class ImportanceSamplingClassifier:
    """
    Multi-class generative classifier trained using
    importance sampling to approximate normalization.
    """

    def __init__(self, num_classes, lr=1e-2,
                 batch_size=64, num_samples=10, max_epochs=50,
                 class_sampler=None):
        """
        Args:
            num_classes (int)
            lr (float)
            batch_size (int)
            num_samples (int): M
            max_epochs (int)
            class_sampler (Sampler): q(y)
        """
        self.K = num_classes
        self.lr = lr
        self.batch_size = batch_size
        self.M = num_samples
        self.max_epochs = max_epochs
        self.class_sampler = class_sampler

        self.W = None  # shape (K, D)
        self.b = None  # shape (K,)

        self.samples = None # (M,)

    def produce_samples(self):
        samples = self.class_sampler.sample(self.M)
        self.samples = samples
        return samples

    def score(self, X):
        """
        Args:
            X (np.ndarray): shape (B, D)

        Returns:
            np.ndarray: shape (B, K)
        """
        # TODO
        return X @ self.W.T + self.b
        pass

    def estimate_normalizer(self, X):
        """
        Importance-sampled estimate of Z(x). Note that you should reuse the samples of y obtained for 1 batch
        Only draw new samples when you move to the next batch in training

        Args:
            X (np.ndarray): shape (B, D)

        Returns:
            np.ndarray: shape (B,)
        """
        # TODO
        if not self.samples:
            self.produce_samples()

        samples = self.samples
        D = X.shape[1]

        z = self.score(X)
        z = z[:, samples] # (N,M)
        z -= np.max(z, axis=1, keepdims=True)
        z = np.exp(np.clip(z, -500,500))

        q_vals = self.class_sampler.prob(self.samples) # (M,)
        return np.mean(z / q_vals , axis=1)
        pass

    def gradients(self, X, y):
        """
        Gradients of IS objective.

        Args:
            X (np.ndarray): shape (B, D)
            y (np.ndarray): shape (B,)

        Returns:
            grad_W,grad_b
                'grad_W': np.ndarray, shape (K, D)
                'grad_b': np.ndarray, shape (K,)
        """
        # TODO
        B, D = X.shape

        Y = np.eye(self.K)[y]

        samples = self.class_sampler.sample(self.M) # (M,)
        q_vals = self.class_sampler.prob(samples)

        scores = self.score(X)

        log_weights = scores[:, samples] - np.log(q_vals+1e-30)
        log_weights -= np.max(log_weights, axis=1, keepdims=True)
        weights = np.exp(np.clip(log_weights, -500, 500))
        Z_hat = np.sum(weights, axis=1, keepdims=True)
        P_sample = weights / Z_hat

        P = np.zeros((B, self.K))
        for m in range(self.M):
            P[:, samples[m]] += P_sample[:, m] # P[x,y] = P_sample[x,y] for all x

        return (P - Y).T @ X, np.sum(P - Y, axis=0)
        pass

    def fit(self, X, y):
        """
        Train using mini-batch gradient descent.

        Args:
            X (np.ndarray): shape (N, D)
            y (np.ndarray): shape (N,)
        """
        # TODO
        # Note that you can use a custom sampler by simply defining it here instead of using the class sampler
        # Please note that 1 epoch means 1 complete pass over the whole data, hence the number of steps in 1 epoch is roughly 
        # data size divided by the batch size
        # The best way to run mini batch is to shuffle the data and then makes passes of the batch size along it

        N,D = X.shape
        self.W = np.zeros((self.K, D))
        self.b = np.zeros(self.K)
        for _ in range(10):
            idx = np.random.permutation(N)
            X_shuf = X[idx]
            y_shuf = y[idx]
            bs = self.batch_size
            for j in range(int(np.ceil(N/bs))):
                batch_x = X_shuf[j*bs : min((j+1)*bs,N)]
                batch_y = y_shuf[j*bs : min((j+1)*bs,N)]
                grad_W, grad_b = self.gradients(batch_x, batch_y)
                self.W -= self.lr * grad_W
                self.b -= self.lr * grad_b
        pass

    def predict_proba(self, X):
        """
        Args:
            X (np.ndarray): shape (N, D)

        Returns:
            np.ndarray: shape (N, K)
        """
        # TODO
        scores = self.score(X)
        return softmax(scores)
        pass

    def predict(self, X):
        """
        Returns the actual prediction on the basis of predicted probabilities

        Args:
            X (np.ndarray): shape (N, D)

        Returns:
            np.ndarray: shape (N,)
        """
        # TODO
        # probs = self.predict_proba(X)
        return np.argmax(self.score(X), axis = 1)
        pass


# ======================================================
# NOISE CONTRASTIVE ESTIMATION CLASSIFIER
# ======================================================

class NCEClassifier:
    """
    Multi-class generative classifier trained using
    Noise Contrastive Estimation.
    """

    def __init__(self, num_classes, lr=1e-2,
                 batch_size=64, noise_ratio=5, max_epochs=500,
                 x_sampler=None, y_sampler=None):
        """
        Args:
            num_classes (int)
            lr (float)
            batch_size (int)
            noise_ratio (int): k
            max_epochs (int)
            x_sampler (Sampler): q(x)
            y_sampler (Sampler): q(y)
        """
        self.K = num_classes
        self.lr = lr
        self.batch_size = batch_size
        self.k = noise_ratio
        self.max_epochs = max_epochs
        self.x_sampler = x_sampler
        self.y_sampler = y_sampler

        self.W = None  # shape (K, D)
        self.b = None  # shape (K,)
        self.c = None  # scalar

    def score(self, X, y):
        """
        Compute p(x,y).

        Args:
            X (np.ndarray): shape (B, D)
            y (np.ndarray): shape (B,)

        Returns:
            np.ndarray: shape (B,)
        """
        # TODO
        
        score = X@self.W.T
        score+= self.b
        
        score= score[np.arange(len(y)),y]        
        
        return score
        
        pass

    def sample_noise(self, num_samples):
        """
        Sample noise pairs from q(x,y).

        Args:
            num_samples (int)

        Returns:
            tuple:
                X_noise (np.ndarray): shape (num_samples, D)
                y_noise (np.ndarray): shape (num_samples,)
        """
        # TODO
        
        X_noise = self.x_sampler.sample(num_samples)
        y_noise = self.y_sampler.sample(num_samples)
        
        return X_noise,y_noise
        
        pass

    def gradients(self, X, y):
        """
        Gradients of NCE objective.

        Args:
            X (np.ndarray): shape (B, D)
            y (np.ndarray): shape (B,)

        Returns:
            grad_W, grad_b, grad_c
                'grad_W': np.ndarray, shape (K, D)
                'grad_b': np.ndarray, shape (K,)
                'grad_c': float
        """
        # TODO
        
        B ,D= X.shape
        N_n = B * self.k
        X_noise, y_noise = self.sample_noise(N_n)
        

        log_kqxy_data = np.log(self.k) + np.log(self.x_sampler.prob(X) + 1e-10) + np.log(self.y_sampler.prob(y)+ 1e-10)
        log_kqxy_noise = np.log(self.k) + np.log(self.x_sampler.prob(X_noise)+ 1e-10) + np.log(self.y_sampler.prob(y_noise)+1e-10)
        
        f_teta = self.score(X,y)
        f_teta_noise = self.score(X_noise,y_noise)
        
        z_data = f_teta - self.c - log_kqxy_data
        z_noise = f_teta_noise - self.c - log_kqxy_noise
        
        P_data = sigmoid(z_data)
        P_noise = sigmoid(-z_noise)
        
        sig_data = P_data - 1
        sig_noise =1- P_noise
        
        grad_c = -(np.sum(sig_data) + np.sum(sig_noise))
        grad_b = np.zeros(self.K)
        np.add.at(grad_b,y,sig_data)
        np.add.at(grad_b,y_noise,sig_noise)
        
        grad_w = np.zeros((self.K,D))
        sig_data = sig_data.reshape(-1,1)
        sig_noise = sig_noise.reshape(-1,1)
        np.add.at(grad_w,y,sig_data* X)
        np.add.at(grad_w, y_noise, sig_noise* X_noise)
            
        return grad_w,grad_b, grad_c
            
        pass

    def fit(self, X, y):
        """
        Train using mini-batch gradient descent.

        Args:
            X (np.ndarray): shape (N, D)
            y (np.ndarray): shape (N,)
        """
        # TODO
        # Note that you can use a custom sampler by simply defining it here instead of using the class sampler
        # Please note that 1 epoch means 1 complete pass over the whole data, hence the number of steps in 1 epoch is roughly 
        # The best way to run mini batch is to shuffle the data and then makes passes of the batch size along it
        
        N, D = X.shape
        self.W = np.zeros((self.K, D))
        self.b = np.zeros(self.K)
        self.c = 0.0

        for epoch in range(5):
            indices = np.random.permutation(N)
            X_shuf, y_shuf = X[indices], y[indices]

            for i in range(0, N, self.batch_size):
                X_batch = X_shuf[i:i+self.batch_size]
                y_batch = y_shuf[i:i+self.batch_size]
                
                gW, gb, gc = self.gradients(X_batch, y_batch)
                
                # Parameter updates 
                self.W -= self.lr * gW
                self.b -= self.lr * gb
                self.c -= self.lr * gc
        
        pass

    def predict_proba(self, X):
        """
        Args:
            X (np.ndarray): shape (N, D)

        Returns:
            np.ndarray: shape (N, K)
        """
        # TODO
        
        scores = X @ self.W.T + self.b
        
        return softmax(scores)
        
        
        pass

    def predict(self, X):
        """
        Returns the actual prediction on the basis of predicted probabilities

        Args:
            X (np.ndarray): shape (N, D)

        Returns:
            np.ndarray: shape (N,)
        """
        # TODO 
        
        probs = self.predict_proba(X)
        
        return np.argmax(probs, axis=1)
        
        pass
