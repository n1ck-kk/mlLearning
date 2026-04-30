import random

learning_rate = 0.001
num_hidden    = 8

weights_input_hidden  = []
weights_hidden_output = []
bias_hidden           = []
bias_output           = random.uniform(-0.5, 0.5)

for i in range(num_hidden) :
    weights_input_hidden.append(random.uniform(-0.5, 0.5))
    weights_hidden_output.append(random.uniform(-0.5, 0.5))
    bias_hidden.append(random.uniform(-0.5, 0.5))

def train(x, y_true) :
    global bias_output

    # forward pass
    pre_relu = []
    hidden   = []
    for i in range(num_hidden) :
        pre_relu.append(weights_input_hidden[i] * x + bias_hidden[i])
        hidden.append(max(0, pre_relu[i]))

    predicted = bias_output
    for i in range(num_hidden) :
        predicted += weights_hidden_output[i] * hidden[i]

    error = y_true - predicted

    # backward pass — hidden_delta must be computed before weights_hidden_output[i] is updated
    for i in range(num_hidden) :
        relu_derivative = 1 if pre_relu[i] > 0 else 0
        hidden_delta    = error * weights_hidden_output[i] * relu_derivative

        weights_hidden_output[i] += learning_rate * error * hidden[i]
        weights_input_hidden[i]  += learning_rate * hidden_delta * x
        bias_hidden[i]           += learning_rate * hidden_delta
        
    bias_output += learning_rate * error

def predict(x) :
    output = bias_output
    for i in range(num_hidden) :
        pre_relu = weights_input_hidden[i] * x + bias_hidden[i]
        output  += weights_hidden_output[i] * max(0, pre_relu)
    return output

training_data = []
for i in range(-30, 31) :
    x = i / 10
    training_data.append((x, x ** 2))

for epoch in range(10000) :
    random.shuffle(training_data)
    for x, y in training_data :
        train(x, y)

print("Neural Net: y = x^2")
x = float(input("Enter x (works best between -3 and 3): "))
print(f"  predicted : {predict(x):.4f}")
print(f"  actual    : {x ** 2:.4f}")
