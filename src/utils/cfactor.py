import numpy as np


def c_factor(n):
    if n <= 1:
        return 0
    return 2.0 * (np.log(n - 1) + np.euler_gamma) - (2.0 * (n - 1) / n)
