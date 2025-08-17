import numpy as np
from random import random

# save activations and derivatives +
# implement backpropagation +
# implement gradient descent
# implement train 
# train our net with some dummy dataset
# make some predictions


class MLP:

    def __init__(self, num_inputs=3, num_hidden=[3, 5], num_outputs=2): # num_hidden = num_hidden_layer [2 neuron, 3 neuron]
        
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs

        layers = [self.num_inputs] + self.num_hidden + [self.num_outputs] # layers = [3] + [3, 5] + [2] --> [3, 3, 5, 2]

        # initiate random weights
        weights = []
        for i in range(len(layers) - 1):
            # random weights between two layers starting from 0 
            w = np.random.rand(layers[i], layers[i+1]) # w = [(3x3 matrix), (3x5 matrix), (5x2 matrix)] 
            weights.append(w)
        self.weights = weights

        activations = []
        for i in range(len(layers)):
            a = np.zeros(layers[i])
            activations.append(a)
        self.activations = activations

        derivatives = []
        for i in range(len(layers)-1):
            d = np.zeros((layers[i], layers[i+1]))
            derivatives.append(a)
        self.derivatives = derivatives

    def forward_propagate(self, inputs):
        # first layer
        activations = inputs
        self.activations[0] = inputs

        for i, w in enumerate(self.weights):
            # calculate net inputs
            # matrix multiplication between activations of the previous layer and weights matrix
            net_inputs = np.dot(activations, w)

            # calculate the activations
            activations = self._sigmoid(net_inputs)
            self.activations[i+1] = activations # we added i+1 bqz W_2 weight connected a_3
            # a_3 = s(h_3)
            # h_3 = a_2 * W_2

        return activations


    def back_propagate(self, error, verbose=False):

        # dE / dW_i = (y - a_[i+1]) s'(h_[i+1]) a_i
        # s'(h_[i+1]) = s(h_[i+1])(1 - s(h_[i+1]))
        # s(h_[i+1]) = a_[i+1]

        # dE / dW_[i-1] = (y - a_[i+1]) s'(h_[i+1]) W_i s'(h_i) a_[i-1]


        for i in reversed(range(len(self.derivatives))):
            activations = self.activations[i+1]
            delta = error * self._sigmoid_derivative(activations) # ndarray([0.1, 0.2]) --> ndarray([[0.1, 0.2]]) 
            delta_reshaped = delta.reshape(delta.shape[0], -1).T

            current_activations = self.activations[i] # ndarray([0.1, 0.2])--> ndarray([[0.1], [0.2]]) 
            current_activations_reshaped = current_activations.reshape(current_activations.shape[0], -1)


            self.derivatives[i] = np.dot(current_activations_reshaped, delta_reshaped)
            error = np.dot(delta, self.weights[i].T)

            if verbose:
                print("Derivatives for W{}: {}".format(i, self.derivatives[i]))

        return error

    def gradient_descent(self, learning_rate, verbose=False):
        for i in range(len(self.weights)):
            weights = self.weights[i]
            if verbose:
                print("Original W{} {}".format(i, weights))

            derivatives = self.derivatives[i]
            
            weights += derivatives * learning_rate # NEDEN EKLİYORUZ ANLAMADIM!!!!!!
            if verbose:
                print("Updates W{} {}".format(i, weights))

    def train(self, inputs, targets, epochs, learning_rate):
        for i in range(epochs):
            sum_error = 0
            for input, target in zip(inputs, targets):
                # forward propagation
                output = self.forward_propagate(input)

                # calculate error
                error = target - output

                # back propagation
                self.back_propagate(error, verbose=False)

                # apply gradient descent
                self.gradient_descent(learning_rate=learning_rate, verbose=False)

                sum_error += self._mse(target, output) # mse is error function we use

            # report error
            print("Error: {} at epoch {}".format(sum_error / len(inputs), i))


    def _mse(self, target, output):
        return np.average((target - output) ** 2)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))
    
    def _sigmoid_derivative(self, x):
        return x * (1.0 - x)
        #s(h_[i+1])(1 - s(h_[i+1]))


if __name__ == "__main__":

    # create a dataset to train a network for the sum operation
    inputs = np.array([[random() / 2 for _ in range(2)] for _ in range(1000)]) # array([[0.1, 0.2], [0.3, 0.4]])
    targets = np.array([[i[0] + i[1]] for i in inputs]) # array([[0.3], [0.7]])

    # create an MLP
    mlp = MLP(2, [5], 1)

    # train our mlp
    mlp.train(inputs, targets, 50, 0.1)

    # create dummy data 
    test_input = np.array([0.3, 0.1])
    test_target = np.array([0.4])

    # get a prediction
    output = mlp.forward_propagate(test_input)
    print()
    print()
    print("Our network believes that {} + {} is equal to {}".format(test_input[0], test_input[1], output[0]))


    