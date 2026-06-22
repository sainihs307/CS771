import numpy as np
import numpy.linalg as lin

# test slogdet on a singular matrix
np.random.seed(42)
A = np.random.randn(10, 10)
Sigma = A.dot(A.T)
Sigma[:, 0] = 0 # force singular
Sigma[0, :] = 0

sign, logdet = lin.slogdet(Sigma)
print(f"slogdet on singular: sign={sign}, logdet={logdet}")

eigvals = np.linalg.eigvalsh(Sigma)
pos_eigvals = eigvals[eigvals > 1e-10]
pseudo_logdet = np.sum(np.log(pos_eigvals))
print(f"pseudo_logdet on singular: {pseudo_logdet}")
