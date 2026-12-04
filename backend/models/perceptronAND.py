"""AND gate learned with the perceptron update rule."""
DATA = [((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1)]


def predict(x, w, b):
    return int(w[0] * x[0] + w[1] * x[1] + b >= 0)


def train(data=DATA, lr=0.1, max_epoches=100, return_history=False):
    w, b = [0.0, 0.0], 0.0
    history = []
    for epoch in range(1, max_epoches + 1):
        mistakes = 0
        for x, target in data:
            error = target - predict(x, w, b)
            for i in range(2):
                w[i] += lr * error * x[i]
            b += lr * error
            mistakes += int(error != 0)
        history.append({'epoch': epoch, 'mistakes': mistakes})
        if mistakes == 0:
            break
    return (w, b, history) if return_history else (w, b)


def main():
    w, b = train()
    for x, _ in DATA:
        print(f'{x[0]} AND {x[1]} = {predict(x, w, b)}')


if __name__ == '__main__':
    main()
