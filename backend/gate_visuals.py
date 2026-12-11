"""Build gate visualizations from the same weights and activations as prediction."""
def visuals(gate, a, b, parameters, predict):
    nodes = [{'id': 'a', 'label': 'Input A', 'value': a, 'layer': 0},
             {'id': 'b', 'label': 'Input B', 'value': b, 'layer': 0}]
    edges = []
    boundaries = []

    def neuron(identifier, label, sources, weights, bias, layer, inclusive=True):
        total = sum(source['value']*weight for source, weight in zip(sources, weights))+bias
        value = int(total >= 0) if inclusive else int(total > 0)
        node = {'id': identifier, 'label': label, 'value': value, 'layer': layer,
                'sum': total, 'bias': bias, 'inclusive': inclusive}
        edges.extend({'source': source['id'], 'target': identifier, 'weight': weight}
                     for source, weight in zip(sources, weights))
        nodes.append(node)
        return node

    if gate == 'XOR':
        hidden = []
        for key, label in [('hidden_or', 'OR'), ('hidden_nand', 'NAND')]:
            p = parameters[key]
            hidden.append(neuron(key, label, nodes[:2], p['weights'], p['bias'], 1))
            boundaries.append({**p, 'label': f'{label} boundary'})
        p = parameters['output_and']
        neuron('out', 'AND → XOR', hidden, p['weights'], p['bias'], 2)
    else:
        neuron('out', gate, nodes[:2], parameters['weights'], parameters['bias'], 1, gate != 'OR')
        boundaries.append({**parameters, 'label': f'{gate} boundary'})
    low, high, size = -.25, 1.25, 30
    grid = [[predict(low+(x+.5)*(high-low)/size, low+(y+.5)*(high-low)/size)
             for x in range(size)] for y in range(size)]
    assert nodes[-1]['value'] == predict(a, b)
    return {'nodes': nodes, 'edges': edges,
            'decision': {'min': low, 'max': high, 'size': size, 'values': grid, 'boundaries': boundaries}}
