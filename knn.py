import numpy as np

class KNNClassifier:
    def __init__(self, k=5, metric="euclidean"):
        ...
    def fit(self, X, y):
        ...
    def predict(self, X):
        # TODO: distances (broadcasting), k smallest (argpartition), majority vote
        ...
