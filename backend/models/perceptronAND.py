# AND gate training data
data = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1)
]


weights = [0.0, 0.0]
bias = 0.0
learning_rate = 0.1

for epoch in range(100):
    mistakes = 0

    for inputs, target in data:
        weighted_sum = (
            inputs[0] * weights[0]
            + inputs[1] * weights[1]
            + bias
        )

        prediction = 1 if weighted_sum >= 0 else 0
        error = target - prediction


        for i in range(2):
            weights[i] += learning_rate * error * inputs[i]

        bias += learning_rate * error

        if error != 0:
            mistakes += 1

    if mistakes == 0:
        break


print("AND gate predictions:")
for inputs, target in data:
    weighted_sum = sum(inputs[i] * weights[i] for i in range(2)) + bias
    prediction = 1 if weighted_sum >= 0 else 0
    print(f"{inputs[0]} AND {inputs[1]} = {prediction}")