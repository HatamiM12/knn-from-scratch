import math

class KNNClassifier:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict_one(self, x):
        distances = []
        for p in self.X_train:
            d = math.sqrt(sum((a - b)**2 for a, b in zip(p, x)))
            distances.append(d)

        pairs = sorted(zip(distances, self.y_train))
        nearest = pairs[:self.k]
        votes = [label for d, label in nearest]
        return max(set(votes), key=votes.count)

    def predict(self, X):
        predictions = []
        for q in X:
            predictions.append(self.predict_one(q))
        return predictions
