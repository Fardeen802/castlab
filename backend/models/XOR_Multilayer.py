"""XOR from two hidden perceptrons (OR and NAND) and an AND output."""
def step(z):
    return int(z >= 0)


def perceptronOR(x1, x2):
    return step(x1 + x2 - 0.5)


def perceptronAND(x1, x2):
    return step(x1 + x2 - 1.5)


def predict(x1, x2):
    hidden_or = perceptronOR(x1, x2)
    hidden_nand = step(-x1 - x2 + 1.5)
    return perceptronAND(hidden_or, hidden_nand)


def main():
    for x1 in (0, 1):
        for x2 in (0, 1):
            print(f'{x1} XOR {x2} = {predict(x1, x2)}')


if __name__ == '__main__':
    main()
