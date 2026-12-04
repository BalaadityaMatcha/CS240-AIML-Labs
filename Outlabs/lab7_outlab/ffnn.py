import numpy as np

class FeedForwardNN:

    def __init__(self, layer_sizes, hidden_activation='relu', output_activation='sigmoid', learning_rate=0.01):
        self.layer_sizes = layer_sizes
        self.hidden_act = hidden_activation
        self.output_act = output_activation
        self.learning_rate = learning_rate

        self.L = len(layer_sizes) - 1
        self.weights = []
        self.biases = []

        self.pre_activations = []
        self.activations = []

        self.initialize_parameters()


    def initialize_parameters(self):
        """
        Initialize all the parameters of the neural network.
        All the weights with appropriate shapes
        Do random initialization using standard normal distribution
        and all the biases.
        For weigths initialize them with a scale of sqrt(2 / in) (To mantain variance)
        """

        # DO NOT REMOVE
        np.random.seed(42)
        #TODO 1
        layers = self.layer_sizes
        for i in range(self.L):
            self.weights.append(np.random.randn(layers[i], layers[i+1]) * np.sqrt(2 / layers[i]))
            self.biases.append(np.random.randn(1, layers[i+1]))


        pass


    def relu(self, z: np.ndarray):
        """
        Implement reLu on z
        z: np.ndarray
        output: np.ndarray with relu applied to it (Same shape as z)
        """

        # TODO 2
        return np.maximum(0, z)
        pass


    def relu_derivative(self, z: np.ndarray):
        """
        Implement the derivative of relu on z
        z: np.ndarray
        output: np.ndarray with relu's derivative (Same shape as z)
        """

        # TODO 3
        return (z > 0)
        pass


    def sigmoid(self, z: np.ndarray):
        """
        Implement sigmoid on z
        z: np.ndarray
        output: np.ndarray with sigmoid applied to it (Same shape as z)
        don't forget to clip
        """

        #TODO 4
        ex = np.exp(np.clip(-z, -500, 500))
        return 1 / (1 + ex)
        pass


    def sigmoid_derivative(self, z: np.ndarray):
        """
        Implement sigmoid derivative on z
        z: np.ndarray
        output: np.ndarray with sigmoid derivative applied to it (Same shape as z)
        don't forget to clip
        """

        #TODO 5
        sz = self.sigmoid(z)
        return sz * (1 - sz)
        pass


    def softmax(self, z: np.ndarray):
        """
        Implement softmax on Z: np.ndarray (N, d)
        Output: np.ndarray with softmax taken on each row (N, d)
        don't forget to make it numerically stable
        """

        # TOOD 6
        z1 = z - np.max(z, axis=1, keepdims=True)
        exp = np.exp(np.clip(z1, -500, 500))
        exp_sum = np.sum(exp, axis=1)
        return  exp / exp_sum.reshape(-1,1)
        pass


    def activate(self, z: np.ndarray, activation_type: str):
        """
        Handle the correct activation function for z.

        Return the value of applying said activation function to z

        """


        #TODO 7
        if activation_type == 'relu': return self.relu(z)
        elif activation_type == 'sigmoid': return self.sigmoid(z)
        elif activation_type == 'softmax': return self.softmax(z)
        elif activation_type == 'linear': return z
        else: raise ValueError("Unsupported activation")
        pass


    def forward_propagation(self, X: np.ndarray):
        """
        Implement Forward propogation.

        Fill in the activations and pre-activations arrays appropriately. 

        return the final output of the neural net (after the output layer activation)

        """
        # TODO 8
        self.pre_activations = []
        self.activations = [X]

        x = X
        for i in range(self.L):
            z = x @ self.weights[i] + self.biases[i]
            self.pre_activations.append(z)
            if (i == self.L - 1):
                x = self.activate(z, self.output_act)
            else:
                x = self.activate(z, self.hidden_act)
            self.activations.append(x)
        return self.activations[-1]


        pass


    def backward_propagation(self, grads: np.ndarray):
        """
        Implement backward propogation

        grads is the gradient of the loss with respect to the output of the final layer. (It is slightly different in semantics from delta so keep that in mind)

        propogate the grad_weights and grad_biases arrays appropriately

        return grad_weights, grad_biases

        """

        grad_weights = [np.zeros_like(w) for w in self.weights]
        grad_biases  = [np.zeros_like(b) for b in self.biases]


        # TODO 9
        m = len(grads)
        delta = grads
        if self.output_act == 'linear':
            delta = grads
        elif self.output_act == 'sigmoid':
            delta = grads * self.sigmoid_derivative(self.pre_activations[-1])
        elif self.output_act == 'softmax':
            s = self.activations[-1] # (N,K)
            stg = np.sum(grads * s, axis=1,keepdims=True)
            g_stg = grads - stg # (N, K)
            delta = s * (g_stg)
        
        def der(x, func):
            if func == 'relu':
                return self.relu_derivative(x)
            if func == 'sigmoid':
                return self.sigmoid_derivative(x)
            if func == 'linear':         
                return np.ones_like(x)

        for i in range(self.L, 0, -1):
            grad_weights[i-1] = self.activations[i-1].T @ delta / m
            grad_biases[i-1] = np.mean(delta, axis = 0).reshape(1, -1)
            if i > 1:
                deriv = der(self.pre_activations[i-2], self.hidden_act)
                delta = (delta @ (self.weights[i-1]).T) * deriv

        return grad_weights, grad_biases




    def update_parameters(self, grad_weights: list, grad_biases: list):
        """
        Update all the paramters according to grad_weights and grad_biases (with learning rate)

        """

        # TODO 10
        for i in range(self.L):
            self.weights[i] -= self.learning_rate * grad_weights[i]
            self.biases[i] -= self.learning_rate * grad_biases[i]
        pass

    def train(self, X: np.ndarray, y: np.ndarray, epochs=10000):
        """
        Train the neural network. For now no need to implement any batching etc. In each epoch run forward backward and update on the whole dataset.
        Assume that we will only do regression with MSE loss.
        """

        for epoch in range(epochs):
            # TODO 11
            output = self.forward_propagation(X)
            grads = output - y
            grad_weights, grad_biases = self.backward_propagation(grads)
            self.update_parameters(grad_weights, grad_biases)
            if epoch % 1000 == 0:
                # FILL in with appropriate losss
                loss = 0.5 * np.mean((output - y)**2)
                print(f"Epoch {epoch} Loss {loss}")
