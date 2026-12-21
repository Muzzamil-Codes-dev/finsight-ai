"""Run Torch outside the LightGBM process to isolate OpenMP runtimes."""

import sys
import numpy as np


def deep(x, y, train, test, kind):
    import torch
    from torch import nn

    torch.backends.mkldnn.enabled = False  # Use native CPU kernels on Apple Silicon.
    torch.manual_seed(42)
    torch.set_num_threads(2)

    class Sequence(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = (
                nn.LSTM(x.shape[-1], 16, batch_first=True)
                if kind == "LSTM"
                else nn.Sequential(
                    nn.Conv1d(x.shape[-1], 16, 3),
                    nn.ReLU(),
                    nn.Conv1d(16, 16, 3, dilation=2),
                    nn.ReLU(),
                    nn.Conv1d(16, 16, 3, dilation=4),
                    nn.ReLU(),
                    nn.Conv1d(16, 16, 3, dilation=8),
                    nn.ReLU(),
                )
            )
            self.out = nn.Linear(16, 1)

        def forward(self, z):
            h = (
                self.encoder(z)[0][:, -1]
                if kind == "LSTM"
                else self.encoder(z.transpose(1, 2))[:, :, -1]
            )
            return self.out(h).flatten()

    def windows(idx):
        return torch.tensor(
            x[idx[:, None] - np.arange(30, -1, -1)]
            .transpose(0, 2, 1, 3)
            .reshape(-1, 31, x.shape[-1]),
            dtype=torch.float32,
        )

    net = Sequence()
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    a, b = windows(train), torch.tensor(y[train].ravel() * 100, dtype=torch.float32)
    for _ in range(4):
        for i in torch.randperm(len(b)).split(256):
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(net(a[i]), b[i])
            loss.backward()
            opt.step()
    with torch.no_grad():
        return net(windows(test)).numpy().reshape(len(test), -1) / 100


if __name__ == "__main__":
    with np.load(sys.argv[1]) as payload:
        np.savez(sys.argv[2], **{k: deep(**payload, kind=k) for k in ("LSTM", "TCN")})
