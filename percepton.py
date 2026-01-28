import numpy as np

class Perceptron:
    def __init__(self, lr=0.001, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.activation_func = self.unit_step_function
        self.weights = None
        self.bias = None
        
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        y_modif = [1 if i>0 else 0 for i in y]
        for _ in range(self.n_iters):
            for index, x_i in enumerate(X):
                linear_result = np.dot(x_i, self.weights) + self.bias
                y_pred = self.activation_func(linear_result)
                update = self.lr * (y_modif[index] - y_pred)
                self.weights += update * x_i
                self.bias += update
    
    def predict(self, X):
        linear_result = np.dot(X, self.weights) + self.bias
        y_predicted = self.activation_func(linear_result)
        return y_predicted
        
    def unit_step_function(self, X):
        return np.where(X>=0, 1, 0)