import torch
import torch.nn as nn

torch.manual_seed(42)

X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [1.0]
])

model = nn.Linear(2, 1)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(3000):
    logits = model(X)
    loss = criterion(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    predictions = (torch.sigmoid(model(X)) >= 0.5).int()

print("OR gate predictions:")
for inputs, prediction in zip(X, predictions):
    a, b = inputs.int().tolist()
    print(f"{a} OR {b} = {prediction.item()}")
    