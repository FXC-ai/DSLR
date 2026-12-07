import numpy as np
from math import exp

def sigmoid (value : float):
    return 1/ (1 + exp(-value))

def scalar_product(x : np.array, thetas : np.array ):
    return np.dot(x, thetas)

def logreg_model(x: np.array , thetas: np.array ):
    return sigmoid(scalar_product(x , thetas))