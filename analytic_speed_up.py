import numpy as np
import matplotlib.pyplot as plt

tau_FDP = 4.5 * np.sqrt(3) * 1e-5
alpha = 1/1e5/np.sqrt(3)
tau_OAP = 5.3

speedup = (tau_FDP + tau_OAP) / (tau_FDP + alpha * tau_OAP)
print(f"Speedup factor: {speedup}")