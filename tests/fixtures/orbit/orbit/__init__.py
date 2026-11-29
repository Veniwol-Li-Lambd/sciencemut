import numpy as np


def projectile_range(speed, angle_deg, g=9.81):
    theta = np.deg2rad(angle_deg)
    return speed ** 2 * np.sin(2 * theta) / g


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    return {"mean": np.mean(x, axis=0), "std": np.std(x, ddof=1, axis=0)}


def decibels(ratio):
    return 10 * np.log10(ratio)
