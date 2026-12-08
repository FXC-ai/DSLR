import numpy as np
from math import exp
import traceback

def sigmoid (value : float):
    try:
        exp(-value)
    except Exception:
        print("Détails complets de l'erreur pour ", value)
        traceback.print_exc()
    return 1/ (1 + exp(-value))

def scalar_product(x : np.array, thetas : np.array ):
    return np.dot(x, thetas)

def logreg_model(x: np.array , thetas: np.array ):
    return sigmoid(scalar_product(x , thetas))