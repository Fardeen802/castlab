"""OR gate learned with a single perceptron."""
DATA = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]


def step(z):
    return int(z > 0)


def predict(x, w, b):
    return step(w[0] * x[0] + w[1] * x[1] + b)


def train(data=DATA, lr=1, max_epoches=20, return_history=False):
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


def test(data, w, b):
    for x, target in data:
        print(f'{x[0]} | {x[1]} | {target} | {predict(x, w, b)}')


def main():
    w, b = train()
    test(DATA, w, b)


if __name__ == '__main__':
    main()
