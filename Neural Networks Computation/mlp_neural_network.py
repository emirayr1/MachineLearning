import numpy as np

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


    def forward_propagate(self, inputs):
        # first layer
        activations = inputs

        for w in self.weights:
            # calculate net inputs
            # matrix multiplication between activations of the previous layer and weights matrix
            net_inputs = np.dot(activations, w)

            # calculate the activations
            activations = self._sigmoid(net_inputs)

        return activations

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))


if __name__ == "__main__":

    # create an MLP
    mlp = MLP()

    # create some inputs
    inputs = np.random.rand(mlp.num_inputs)

    # perform forward propagation
    outputs = mlp.forward_propagate(inputs)

    # print the results
    print("The network input is: {}".format(inputs))
    print("The network output is: {}".format(outputs))
