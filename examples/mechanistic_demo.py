"""Offline wiring check. The synthetic shortcut is known by construction."""
import torch
from torch import nn

from xraymind.mechanistic import patch_channels
from xraymind.selective import selective_curve_for_label


class ToyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Identity()
        self.classifier = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[1., 4., 0.]]))

    def forward(self, x):
        return self.classifier(self.features(x)).sigmoid()


def demo():
    # Columns represent signal, shortcut and irrelevant feature.
    x = torch.tensor([[1., -2., 4.], [-1., 2., 1.], [2., 0., 5.],
                      [-2., 0., 6.], [3., 0., 7.], [-3., 0., 8.]])
    truth = [1, 0, 1, 0, 1, 0]
    model = ToyClassifier().eval()
    donors = x.clone()
    donors[:, 1] = 0
    result = patch_channels(model, x, donors, layer="features", channels=[1], target=0)
    scores = result.baseline.sigmoid().numpy()
    stability = (1 / (1 + result.effect.abs())).numpy()
    for name, confidence in [("margin", None), ("stability", stability)]:
        table = selective_curve_for_label(truth, scores, "toy", coverage_grid=[2/3, 1.],
                                          confidence=confidence)
        print(name)
        print(table[["coverage", "n_evaluated", "selective_risk"]].to_string(index=False))


if __name__ == "__main__":
    demo()
