"""Step 3: train the small model that recognizes the phrase, and save it as ONNX.

    train.py OUTPUT.onnx [STEPS]

The model is three small recurrent networks (GRUs) whose answers are averaged: 0.4 MB in all.
A plain network was much worse at telling "hey Fikiti" from phrases that merely sound like it.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from features import DATA, NOISE, PARTIAL, PHRASE, POSITIVE, TALK

PER_STEP = {POSITIVE: 256, PARTIAL: 64, PHRASE: 384, TALK: 448, NOISE: 32}
LOOK_BACK = 1500  # every this many steps, find the worst mistakes and practise those more


class Network(nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.prepare = nn.Sequential(nn.LayerNorm(96), nn.Dropout(0.15))
        self.gru = nn.GRU(96, width, batch_first=True)
        self.decide = nn.Sequential(nn.Dropout(0.3), nn.Linear(width, 1))

    def forward(self, x):
        return self.decide(self.gru(self.prepare(x))[0][:, -1])


class Average(nn.Module):
    def __init__(self, networks: list[Network]) -> None:
        super().__init__()
        self.networks = nn.ModuleList(networks)

    def forward(self, x):
        return torch.sigmoid(torch.stack([net(x) for net in self.networks]).mean(0))


def train(seed: int, steps: int) -> dict:
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts = [np.load(f) for f in sorted(DATA.glob("examples*.npz"))]
    x = torch.from_numpy(np.concatenate([p["examples"] for p in parts]))
    kinds = np.concatenate([p["kinds"] for p in parts])
    of_kind = {k: np.flatnonzero(kinds == k) for k in PER_STEP}
    wrong = np.flatnonzero(kinds != POSITIVE)

    net = Network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, steps)
    mistakes = np.array([], int)
    for step in range(1, steps + 1):
        batch = [rng.choice(of_kind[k], n) for k, n in PER_STEP.items()]
        if len(mistakes):
            batch.append(rng.choice(mistakes, 192))
        batch = np.concatenate(batch)
        wanted = torch.from_numpy((kinds[batch] == POSITIVE).astype(np.float32))
        scores = net(x[batch].float() + torch.randn(len(batch), 16, 96) * 0.5)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(scores, wanted * 0.98 + 0.01, reduction="none")
        # Waking by mistake counts for more and more as training goes on.
        loss = (loss * torch.where(wanted > 0, 1.0, 1.0 + 4 * step / steps)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % LOOK_BACK == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                p = torch.cat([torch.sigmoid(net(x[i:i + 8192].float()))[:, 0] for i in range(0, len(x), 8192)]).numpy()
            net.train()
            mistakes = wrong[np.argsort(-p[wrong])[:max(4000, len(wrong) // 100)]]
            print(f"network {seed}, step {step}: caught {np.mean(p[of_kind[POSITIVE]] > 0.5):.1%}, woke by mistake on "
                  f"{(p[wrong] > 0.5).sum()} of {len(wrong)}", flush=True)
    return {k: v.numpy() for k, v in net.state_dict().items()}


def main() -> None:
    output, steps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    with ProcessPoolExecutor(3) as pool:
        trained = list(pool.map(train, range(3), [steps] * 3))
    networks = [Network() for _ in trained]
    for net, weights in zip(networks, trained):
        net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    torch.onnx.export(Average(networks).eval(), (torch.zeros(1, 16, 96),), output,
                      input_names=["features"], output_names=["score"], external_data=False)


if __name__ == "__main__":
    main()
