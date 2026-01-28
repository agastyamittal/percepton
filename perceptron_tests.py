import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn import datasets
from percepton import Perceptron
import time

start_time = time.perf_counter()

def accuracy(y_true, y_pred):
    accuracy = np.sum(y_true == y_pred) / len(y_true)
    return accuracy

X, y = datasets.make_blobs(n_samples=150, n_features=2, centers=2, cluster_std=1.05, random_state=2)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)

per = Perceptron(lr=0.001, n_iters=1000)

per.fit(X_train, y_train)
pred = per.predict(X_test)
print("Accuracy: ", accuracy(y_test, pred))

end_time = time.perf_counter()

print("Time: ", end_time-start_time)

figure = plt.figure()
ax = figure.add_subplot(1,1,1)
plt.scatter(X_train[:,0], X_train[:,1], marker = "o", c=y_train)
x0_1 = np.amin(X_train[:, 0])
x0_2 = np.amax(X_train[:, 0])
x1_1 = (-per.weights[0] * x0_1 - per.bias) / per.weights[1]
x1_2 = (-per.weights[0] * x0_2 - per.bias) / per.weights[1]
ax.plot([x0_1, x0_2], [x1_1, x1_2], "k")
ymin = np.amin(X_train[:, 1])
ymax = np.amax(X_train[:, 1])
ax.set_ylim([ymin - 3, ymax + 3])
plt.show()