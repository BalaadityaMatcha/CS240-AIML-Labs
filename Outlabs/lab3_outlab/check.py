import numpy as np

y = np.random.randn(10)
print(y.shape)
print(y)
y = np.where(y>0, 1, -1)
print(y.shape)
print(y)