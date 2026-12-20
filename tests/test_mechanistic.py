import unittest

import torch
from torch import nn

from xraymind.mechanistic import patch_channels


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Identity()
        self.classifier = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(torch.tensor([[0., 0.], [2., -3.]]))

    def forward(self, x):
        h = self.block(x)
        if h.ndim == 4:
            h = h.mean((2, 3))
        return self.classifier(h).sigmoid()


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.net = Net().eval()
        self.x = torch.tensor([[2., 1.], [0., 2.]])
        self.d = torch.tensor([[9., 0.], [8., 4.]])

    def patch(self, x, d, channels=(1,)):
        return patch_channels(self.net, x, d, layer="block", channels=channels, target=1)

    def test_signed_logits_and_pair_order(self):
        original = self.x.clone()
        r = self.patch(self.x, self.d)
        torch.testing.assert_close(r.baseline, torch.tensor([1., -6.]))
        torch.testing.assert_close(r.effect, torch.tensor([-3., 6.]))
        torch.testing.assert_close(self.x, original)
        self.assertFalse(r.patched.requires_grad)
        self.assertFalse(self.net.block._forward_hooks)

    def test_spatial_full_replacement_and_self_control(self):
        x = self.x[:, :, None, None].expand(-1, -1, 3, 3)
        d = self.d[:, :, None, None].expand_as(x)
        torch.testing.assert_close(self.patch(x, d, (0, 1)).patched, self.patch(d, d).baseline)
        torch.testing.assert_close(self.patch(x, x).effect, torch.zeros(2))

    def test_invalid_channel_and_cleanup(self):
        for ids in [(), (-1,), (2,), (0, 0)]:
            with self.assertRaises(ValueError):
                self.patch(self.x, self.d, ids)
            self.assertFalse(self.net.block._forward_hooks)
            self.assertFalse(self.net.classifier._forward_hooks)

    def test_reject_training_and_mismatch(self):
        with self.assertRaises(ValueError):
            self.patch(self.x, self.d[:1])
        self.net.train()
        with self.assertRaises(ValueError):
            self.patch(self.x, self.d)

    def test_reject_reused_layer(self):
        block = self.net.block
        self.net.block = nn.Sequential(block, block)
        with self.assertRaises(ValueError):
            patch_channels(self.net, self.x, self.d, layer="block.0", channels=[1], target=1)
