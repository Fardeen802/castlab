"""Sequence regressors, trained from scratch on daily temperatures."""
from torch import nn


class TemperatureModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        recurrent = {'SimpleRNN': nn.RNN, 'LSTM': nn.LSTM, 'GRU': nn.GRU}[kind]
        self.recurrent = recurrent(input_size=1, hidden_size=32, batch_first=True)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        sequence, _ = self.recurrent(x)
        return self.output(sequence[:, -1, :]).squeeze(-1)
