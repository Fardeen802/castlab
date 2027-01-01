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


def train():
    # Fit the hidden truth tables and the output conjunction together.
    params = {name: {"weights": [0, 0], "bias": 0}
              for name in ("hidden_or", "hidden_nand", "output_and")}
    history = []
    for epoch in range(1, 101):
        mistakes = 0
        for a in (0, 1):
            for b in (0, 1):
                u, v = int(a or b), int(not (a and b))
                for name, x, y, target in (("hidden_or", a, b, u),
                                            ("hidden_nand", a, b, v),
                                            ("output_and", u, v, u*v)):
                    neuron = params[name]
                    w = neuron["weights"]
                    delta = target - step(x*w[0] + y*w[1] + neuron["bias"])
                    mistakes += abs(delta)
                    w[0] += delta*x
                    w[1] += delta*y
                    neuron["bias"] += delta
        history.append({"epoch": epoch, "mistakes": mistakes})
        if not mistakes:
            break

    def forward(a, b):
        def activate(name, x, y):
            p = params[name]
            return step(x*p["weights"][0] + y*p["weights"][1] + p["bias"])
        return activate("output_and", activate("hidden_or", a, b),
                        activate("hidden_nand", a, b))

    return forward, params, history
