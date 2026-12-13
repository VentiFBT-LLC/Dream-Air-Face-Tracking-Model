# Dream Air Eye Tracking: the eye network, model format "facet-eye" v3 (the trainer developed in Facet's eye tracking).
# Ported from Facet's eye tracking (payload/eye/tools/facet_eye/model.py), which built on this app's small residual network.
"""One small residual network for both eyes. Input [n, 2, S, S]: the normalised eye image (right eye mirrored) and a
constant channel with the eye id. Outputs, in this order (the ONNX contract):
    gaze [n,2]          yaw, pitch in units of GAZE_SCALE_DEG (right eye: mirrored yaw)
    gaze_logvar [n,2]   log variance of each (how unsure; the live engine weighs the two eyes with it)
    openness, squint, wide, brow_up, brow_down [n,1] each, 0..1
    pupil [n,3]         only with a pupil head (contract v3.1): where the pupil is in the input, x and y 0..1 from the left or
                        top edge (right eye: as mirrored), and a logit of it being visible
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

GAZE_SCALE_DEG = 20.0
OUTPUTS = ["gaze", "gaze_logvar", "openness", "squint", "wide", "brow_up", "brow_down"]
PUPIL_OUTPUT = "pupil"


def _conv(cin, cout, stride=1, act=True):
    layers = [nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers)


class Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(_conv(cin, cout, stride), _conv(cout, cout, 1, act=False))
        self.skip = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class EyeNet(nn.Module):
    """Stem (stride 2), four stages (the last three halve the size), a 1x1 squeeze, and a flattened map so the
    position of the iris is kept rather than averaged away."""

    def __init__(self, size=112, width=32, depth=1, pupil=False):
        super().__init__()
        w = width
        chans = [w, 2 * w, 4 * w, 6 * w]
        self.stem = _conv(2, w, 2)
        blocks, cin = [], w
        for i, c in enumerate(chans):
            for j in range(depth if i == 0 else depth + 1):
                blocks.append(Residual(cin, c, 2 if (j == 0 and i > 0) else 1))
                cin = c
        self.stages = nn.Sequential(*blocks)
        fm = -(-size // 16)
        self.squeeze = nn.Sequential(nn.Conv2d(cin, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * fm * fm, 256), nn.SiLU(inplace=True), nn.Dropout(0.1))
        self.gaze = nn.Linear(256, 4)
        self.lids = nn.Linear(256, 5)
        self.pupil = None
        if pupil:
            # its own random numbers: without a pupil loss, the rest trains exactly as a network without the head
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(0x9A91)
                self.pupil = nn.Linear(256, 3)

    @property
    def outputs(self):
        return OUTPUTS + ([PUPIL_OUTPUT] if self.pupil is not None else [])

    def forward(self, x):
        h = self.fc(self.squeeze(self.stages(self.stem(x))))
        g = self.gaze(h)
        lids = torch.sigmoid(self.lids(h))
        out = (g[:, :2], g[:, 2:].clamp(-8, 6), lids[:, 0:1], lids[:, 1:2], lids[:, 2:3], lids[:, 3:4], lids[:, 4:5])
        if self.pupil is not None:
            p = self.pupil(h)
            out = out + (torch.cat([p[:, :2] + 0.5, p[:, 2:]], 1),)
        return out


def build(cfg):
    return EyeNet(size=cfg["size"], width=cfg.get("width", 32), depth=cfg.get("depth", 1), pupil=bool(cfg.get("pupil")))
