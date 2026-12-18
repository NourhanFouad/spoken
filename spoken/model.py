"""Three learned models and two baselines, all in numpy."""

import numpy as np


class Majority:
    name = "majority_class"

    def fit(self, features, labels):
        values, counts = np.unique(labels, return_counts=True)
        self.label = int(values[np.argmax(counts)])
        return self

    def predict(self, features):
        return np.full(len(features), self.label)


class NearestCentroid:
    name = "nearest_centroid"

    def fit(self, features, labels):
        self.labels = np.unique(labels)
        self.centroids = np.stack([features[labels == label].mean(axis=0) for label in self.labels])
        return self

    def predict(self, features):
        distances = ((features[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        return self.labels[np.argmin(distances, axis=1)]


class Softmax:
    name = "softmax"

    def __init__(self, epochs=60, learning_rate=0.3, l2=1e-3, batch=64, seed=0):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.batch = batch
        self.seed = seed

    def fit(self, features, labels):
        self.classes = np.unique(labels)
        index = {label: position for position, label in enumerate(self.classes)}
        targets = np.array([index[label] for label in labels])
        rows, columns = features.shape
        self.weights = np.zeros((len(self.classes), columns), dtype=np.float32)
        self.bias = np.zeros(len(self.classes), dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        for epoch in range(self.epochs):
            order = rng.permutation(rows)
            rate = self.learning_rate / (1.0 + 0.05 * epoch)
            for start in range(0, rows, self.batch):
                batch = order[start:start + self.batch]
                x = features[batch]
                logits = x @ self.weights.T + self.bias
                logits -= logits.max(axis=1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                probabilities[np.arange(len(batch)), targets[batch]] -= 1.0
                self.weights -= rate * ((probabilities.T @ x) / len(batch) + self.l2 * self.weights)
                self.bias -= rate * probabilities.mean(axis=0)
        return self

    def predict(self, features):
        return self.classes[np.argmax(features @ self.weights.T + self.bias, axis=1)]


class MLP:
    """One hidden layer with ReLU: enough to beat a linear model on speech frames."""

    name = "mlp"

    def __init__(self, hidden=128, epochs=60, learning_rate=0.02, batch=64, l2=1e-4, seed=0):
        self.hidden = hidden
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch = batch
        self.l2 = l2
        self.seed = seed

    def fit(self, features, labels):
        self.classes = np.unique(labels)
        index = {label: position for position, label in enumerate(self.classes)}
        targets = np.array([index[label] for label in labels])
        rows, columns = features.shape
        rng = np.random.default_rng(self.seed)
        self.first = rng.normal(0, np.sqrt(2.0 / columns), (columns, self.hidden)).astype(np.float32)
        self.first_bias = np.zeros(self.hidden, dtype=np.float32)
        self.second = rng.normal(0, np.sqrt(2.0 / self.hidden),
                                 (self.hidden, len(self.classes))).astype(np.float32)
        self.second_bias = np.zeros(len(self.classes), dtype=np.float32)
        for epoch in range(self.epochs):
            order = rng.permutation(rows)
            rate = self.learning_rate / (1.0 + 0.03 * epoch)
            for start in range(0, rows, self.batch):
                batch = order[start:start + self.batch]
                x = features[batch]
                hidden = np.maximum(0.0, x @ self.first + self.first_bias)
                logits = hidden @ self.second + self.second_bias
                logits -= logits.max(axis=1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                probabilities[np.arange(len(batch)), targets[batch]] -= 1.0
                gradient_second = hidden.T @ probabilities / len(batch) + self.l2 * self.second
                gradient_hidden = (probabilities @ self.second.T) * (hidden > 0)
                gradient_first = x.T @ gradient_hidden / len(batch) + self.l2 * self.first
                self.second -= rate * gradient_second
                self.second_bias -= rate * probabilities.mean(axis=0)
                self.first -= rate * gradient_first
                self.first_bias -= rate * gradient_hidden.mean(axis=0)
        return self

    def predict(self, features):
        hidden = np.maximum(0.0, features @ self.first + self.first_bias)
        return self.classes[np.argmax(hidden @ self.second + self.second_bias, axis=1)]
