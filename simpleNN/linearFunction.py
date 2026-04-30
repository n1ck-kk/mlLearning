import numpy, random, os
lr = 0.01 #learning rate
bias = 1 #value of bias
weights = [random.random(),random.random()] #1 input 1 output

# y = 2x + 1
def linearNNN(input, output) : 
    outputP = input*weights[0] + bias*weights[1]

    error = output - outputP

    # print("input1: ", input)
    # print("output: ", output) 
    # print("weights[0]: ", weights[0])  
    # print("weights[1]: ", weights[1])  
    # print("raw outputp: ", input*weights[0]+bias*weights[1])  
    # print("error: ", error)
    # print()

    weights[0] += error * input * lr
    weights[1] += error * bias * lr

for i in range(5000) :
    linearNNN(1, 3)
    linearNNN(0, 1)
    linearNNN(2, 5)
    linearNNN(3, 7)
    linearNNN(10, 21)

print("NeuralNet: y=2x+1 ")
print("Enter x: ")
x = int(input())

outputP = x*weights[0] + bias*weights[1]

print("2 * ",x, " + 1 = ", outputP)   