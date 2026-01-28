# What is a Perceptron?

A Perceptron is a simple binary classifier. It is also the basic unit of a Artificial Neural Network.

## How does a Perceptron work?

Perceptrons share some similarities with Logistic Regression. 
Firstly, Perceptrons take input features, and computes the weighted sum (with a bias). 
It then puts the result into a activation function, which in this case is the unit step function, which assigns the result a value of 1 if the weighted sum is larger or equal to 0, and 0 otherwise. 
The Perceptron learns by updating weights when a result is misclassified. 
This proccess is looped until we reach n_iters (max epochs), or all the data is classified correctly.

## An important thing to note

Perceptrons conduct binary classification through a **linear decision boundary.** This means if the data is non-linearly separable, the perceptron won't be able to fully converge. This can be fine if the data still follows a roughly linearly separable pattern.

## Experiments with time

I noticed that changing the learning rate from 0.001 to 0.1 and decreasing the number of iterations from 1000 to 10 sped the model up from approx. 0.724 seconds to approx. 0.008 seconds, without sacrificing accuracy. Notice how the scaling of learning rate and number of iterations were equivalent in opposite directions (0.001 * **100** = 0.1, 1000 / **100** = 10). When I tried to change the learning rate from 0.1 to 1 and the number of iterations from 10 to 1, I noticed that the model sped up again (0.002 seconds), but the line was nowhere near accurate (accuracy reading in console stayed at 1 since the line only misclassified a couple of points that were not in the test set). This showed me how even if the total learning was the same (lr * n_iters), the model still needs multiple iterations in order to fit properly. 

Graph when lr = 0.001, 0.1, n_iters = 1000, 10:

![Graph when lr = 0.001, 0.1, n_iters = 1000, 10](image-1.png)


Graph when lr = 1, n_iters = 1:

![Graph when lr = 1, n_iters = 1](image.png)


## Other Learnings

- The Perceptron model is useful, but limited on its own.
- The Perceptron model works best on linearly separable data. 
- No probabilistic interpretations, like in Logistic Regression