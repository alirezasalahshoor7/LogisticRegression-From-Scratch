import numpy as np

class LogisticRegression:

    def __init__(self, learning_rate=0.01, max_iters=1000, threshold = 0.5):
        # let's store some hyperparameters...
        self.learning_rate = learning_rate
        self.max_iter = max_iters
        self.threshold = threshold
        # better storing weights and bias in class level then initialize them later
        self.n_samples = None
        self.n_features = None
        self.weights = None
        self.bias = None

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def fit(self,X_train,Y_train):
        # storing some useful parameters first
        self.n_features = X_train.shape[1]
        self.n_samples = X_train.shape[0]
        # initializing weights from a normal distribution and bias
        mean = 0
        std = 0.01
        self.weights = np.random.normal(mean,std,self.n_features)
        self.bias = 0
        # let's design the training loop
        for _ in range(self.max_iter):
            # first we apply a linear model on data...then a sigmoid to get y_predicted
            linear_model = np.dot(X_train,self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)
            # let's define derivatives of parameters with respect to loss function
            weights_derivative = (1/self.n_samples) * np.dot(X_train.T,(y_predicted-Y_train))
            bias_derivative = (1/self.n_samples) * np.sum(y_predicted-Y_train)
            # now let's apply the optimization step
            self.weights -= self.learning_rate * weights_derivative
            self.bias -= self.learning_rate * bias_derivative

    def predict(self,X_test):
        linear = np.dot(X_test,self.weights)+self.bias
        temp = self._sigmoid(linear)
        # setting the output with a threshold
        predicted_classes = [1 if y>self.threshold else 0 for y in temp]
        return np.array(predicted_classes)

    def score(self, X_test, Y_test):
        predicted_labels = self.predict(X_test)

        return np.sum(predicted_labels == Y_test) / len(predicted_labels)
