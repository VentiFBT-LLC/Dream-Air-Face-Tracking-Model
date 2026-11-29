"""Trains your personal eye model on your recordings and exports it for live tracking.

The app runs this for you (Train tab). By hand:
    python -m eyetrack.train --data App/data/sessions --out App/models [--watch]

--watch keeps going: it picks up new recordings (even one that's still recording),
keeps training, and re-exports the model every so often. Live tracking reloads it
automatically, so tracking gets better while you calibrate.

Writes to --out:
    model.onnx          the model live tracking uses
    model_meta.json     input size, label scales, validation scores
    checkpoint.pt       for continuing training later
    train_status.json   progress for the app
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # the app checks for this and explains what to do
    print("PyTorch isn't installed. Run 'Build App.bat' again; it installs the training tools.", flush=True)
    raise

from .dataset import SessionData, find_sessions, label_summary

GAZE_SCALE = 20.0  # degrees per network unit
MODEL_VERSION = 2
OUTPUTS = ["gaze", "gaze_logvar", "openness", "squint", "wide", "brow_up", "brow_down"]


# --------------------------------------------------------------------------- model
def conv_bn(cin, cout, stride=1, groups=1):
    k = 3
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class Block(nn.Module):
    """Residual block: 3x3 -> 3x3, optional downsample."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.a = conv_bn(cin, cout, stride)
        self.b = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))

    def forward(self, x):
        return F.silu(self.b(self.a(x)) + self.skip(x))


class EyeNet(nn.Module):
    """One small network for both eyes (right eye arrives mirrored, channel 2 says which eye)."""

    def __init__(self, width=32, size=112):
        super().__init__()
        w = width
        self.stem = conv_bn(2, w, 2)                       # 56
        self.layers = nn.Sequential(
            Block(w, w, 1), Block(w, 2 * w, 2),            # 28
            Block(2 * w, 2 * w, 1), Block(2 * w, 4 * w, 2),  # 14
            Block(4 * w, 4 * w, 1), Block(4 * w, 6 * w, 2),  # 7
            Block(6 * w, 6 * w, 1))
        c = 6 * w
        # keep "where" information (pupil position) instead of averaging it away:
        # squeeze channels, then flatten the 7x7 map (fixed size, exports cleanly to ONNX)
        fm = -(-size // 16)
        self.pool = nn.Sequential(nn.Conv2d(c, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * fm * fm, 256), nn.SiLU(inplace=True), nn.Dropout(0.1))
        self.gaze = nn.Linear(256, 4)    # yaw, pitch, log-variance yaw, log-variance pitch
        self.lids = nn.Linear(256, 5)    # openness, squint, wide, brow up, brow down (logits)

    def forward(self, x):
        h = self.fc(self.pool(self.layers(self.stem(x))))
        g = self.gaze(h)
        lids = torch.sigmoid(self.lids(h))
        return (g[:, :2], g[:, 2:].clamp(-8, 6), lids[:, 0:1], lids[:, 1:2], lids[:, 2:3],
                lids[:, 3:4], lids[:, 4:5])


# --------------------------------------------------------------------------- augmentation (GPU)
def augment(x, strength=1.0):
    """x: float [N,1,H,W] in 0..1. Simulates headset slipping, lighting, blur, noise, lashes."""
    n, _, h, w = x.shape
    dev = x.device
    s = strength
    ang = (torch.rand(n, device=dev) - 0.5) * 2 * math.radians(7) * s
    sc = 1 + (torch.rand(n, device=dev) - 0.5) * 0.16 * s
    tx = (torch.rand(n, device=dev) - 0.5) * 0.12 * s
    ty = (torch.rand(n, device=dev) - 0.5) * 0.12 * s
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    # brightness / contrast / gamma
    gamma = torch.exp((torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.7 * s)
    x = x.clamp(1e-4, 1) ** gamma
    x = x * (1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.5 * s) + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.2 * s
    # uneven IR lighting: a soft gradient across the image
    gx = torch.linspace(-1, 1, w, device=dev).view(1, 1, 1, w)
    gy = torch.linspace(-1, 1, h, device=dev).view(1, 1, h, 1)
    a = (torch.rand(n, 2, 1, 1, device=dev) - 0.5) * 0.25 * s
    x = x * (1 + a[:, :1] * gx + a[:, 1:] * gy)
    # blur some images (focus / motion)
    blur = torch.rand(n, device=dev) < 0.25 * s
    if blur.any():
        k = torch.tensor([1, 4, 6, 4, 1], device=dev, dtype=x.dtype)
        k = (k[:, None] * k[None, :]) / 256
        xb = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="replicate"), k.view(1, 1, 5, 5))
        x = x.clone()
        x[blur] = xb
    # occlusion bands / blobs (lashes, reflections) on a few images
    occ = torch.rand(n, device=dev) < 0.15 * s
    if occ.any():
        idx = occ.nonzero().flatten()
        for i in idx.tolist():
            y0 = int(torch.randint(0, h - 8, (1,)))
            hh = int(torch.randint(3, 10, (1,)))
            x[i, :, y0:y0 + hh, :] = x[i, :, y0:y0 + hh, :] * float(torch.rand(1)) * 0.6
    x = x + torch.randn_like(x) * (0.02 * s * torch.rand(n, 1, 1, 1, device=dev))
    return x.clamp(0, 1)


def to_net(x_u01, eye):
    """[N,1,H,W] 0..1 + eye ids [N] -> network input; same normalisation as dataset.normalize."""
    x = x_u01 * 255.0
    m = x.mean(dim=(2, 3), keepdim=True)
    sd = x.var(dim=(2, 3), keepdim=True, unbiased=False).sqrt().clamp_min(4.0)
    x = (x - m) / sd
    e = eye.view(-1, 1, 1, 1).expand_as(x)
    return torch.cat([x, e], 1)


# --------------------------------------------------------------------------- loss / metrics
def losses(out, y):
    gaze, logvar, op, sq, wd, bu, bd = out
    yaw_pitch = y[:, 0:2] / GAZE_SCALE
    gmask = (y[:, 6] > 0.5) & ~torch.isnan(yaw_pitch).any(1)
    total = gaze.sum() * 0.0
    parts = {}
    if gmask.any():
        err = (gaze[gmask] - yaw_pitch[gmask]) ** 2
        lv = logvar[gmask]
        # Gaussian NLL: learns how sure it is about each image (used to blend the two eyes live)
        nll = 0.5 * (err * torch.exp(-lv) + lv)
        huber = F.smooth_l1_loss(gaze[gmask], yaw_pitch[gmask], beta=0.05, reduction="none")
        total = total + (nll.mean() * 0.5 + huber.mean() * 10.0)
        parts["gaze"] = float(huber.mean().detach())
    for name, pred, col, w in (("open", op, 2, 3.0), ("squint", sq, 3, 1.5), ("wide", wd, 4, 1.5),
                               ("brow_up", bu, 8, 1.0), ("brow_down", bd, 9, 1.0)):
        t = y[:, col]
        m = ~torch.isnan(t)
        if m.any():
            l = F.smooth_l1_loss(pred[m, 0], t[m].clamp(0, 1), beta=0.1)
            total = total + w * l
            parts[name] = float(l.detach())
    return total, parts


@torch.no_grad()
def evaluate(model, X, Y, E, device, bs=1024):
    model.eval()
    gaze_err, open_err, sq_err, wd_err, closed_acc, bu_err, bd_err = [], [], [], [], [], [], []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device).float().unsqueeze(1) / 255.0
        eb = torch.from_numpy(E[i:i + bs]).to(device)
        yb = torch.from_numpy(Y[i:i + bs]).to(device)
        g, lv, op, sq, wd, bu, bd = model(to_net(xb, eb))
        m = (yb[:, 6] > 0.5) & ~torch.isnan(yb[:, 0:2]).any(1)
        if m.any():
            d = (g[m] * GAZE_SCALE - yb[m, 0:2])
            gaze_err.append(torch.sqrt((d ** 2).sum(1)).cpu())
        for lst, pred, col in ((open_err, op, 2), (sq_err, sq, 3), (wd_err, wd, 4), (bu_err, bu, 8), (bd_err, bd, 9)):
            t = yb[:, col]
            mm = ~torch.isnan(t)
            if mm.any():
                lst.append((pred[mm, 0] - t[mm]).abs().cpu())
        t = yb[:, 2]
        mm = (t < 0.15) | (t > 0.85)
        if mm.any():
            closed_acc.append(((op[mm, 0] < 0.5) == (t[mm] < 0.5)).float().cpu())

    def mean(lst):
        return float(torch.cat(lst).mean()) if lst else None

    def pct(lst, q):
        return float(torch.quantile(torch.cat(lst), q)) if lst else None

    return {"gaze_err_deg": mean(gaze_err), "gaze_err_deg_p90": pct(gaze_err, 0.9),
            "openness_err": mean(open_err), "blink_accuracy": mean(closed_acc),
            "squint_err": mean(sq_err), "wide_err": mean(wd_err),
            "brow_up_err": mean(bu_err), "brow_down_err": mean(bd_err)}


@torch.no_grad()
def phase_scores(model, X, Y, E, device, bs=1024):
    """How hard each kind of prompt still is (1.0 = about our target). Used for top-up sessions."""
    from .dataset import PHASES
    model.eval()
    errs = {}
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device).float().unsqueeze(1) / 255.0
        eb = torch.from_numpy(E[i:i + bs]).to(device)
        g, lv, op, sq, wd, bu, bd = [o.float().cpu().numpy() for o in model(to_net(xb, eb))]
        y = Y[i:i + bs]
        for j in range(len(y)):
            ph = PHASES[int(y[j, 7])] if 0 <= int(y[j, 7]) < len(PHASES) else "other"
            terms = []
            if y[j, 6] > 0.5 and not np.isnan(y[j, 0:2]).any():
                terms.append(float(np.hypot(*(g[j] * GAZE_SCALE - y[j, 0:2]))) / 2.0)   # 2 deg target
            for col, pred, tgt in ((2, op, 0.08), (3, sq, 0.08), (4, wd, 0.08), (8, bu, 0.1), (9, bd, 0.1)):
                if not np.isnan(y[j, col]):
                    terms.append(abs(float(pred[j, 0]) - float(y[j, col])) / tgt)
            if terms:
                errs.setdefault(ph, []).append(max(terms))
    return {ph: float(np.mean(v)) for ph, v in errs.items() if len(v) >= 20}


def score_of(m):
    """One number to compare models (lower is better): gaze degrees + eyelid/squint/wide/brow errors."""
    if not m or m.get("gaze_err_deg") is None:
        return 99.0
    s = m["gaze_err_deg"]
    for k, w in (("openness_err", 10), ("squint_err", 5), ("wide_err", 5), ("brow_up_err", 3), ("brow_down_err", 3)):
        if m.get(k) is not None:
            s += w * m[k]
    return s


def describe(m):
    def f(v, fmt):
        return "n/a" if v is None else fmt.format(v)
    return (f"gaze error {f(m['gaze_err_deg'], '{:.2f}')}° (90% under {f(m['gaze_err_deg_p90'], '{:.1f}')}°), "
            f"blink {f(m['blink_accuracy'] and m['blink_accuracy'] * 100, '{:.0f}')}% right, "
            f"eyelid error {f(m['openness_err'], '{:.2f}')}, squint {f(m['squint_err'], '{:.2f}')}, "
            f"wide {f(m['wide_err'], '{:.2f}')}"
            + (f", brows {f(m.get('brow_up_err'), '{:.2f}')}/{f(m.get('brow_down_err'), '{:.2f}')}"
               if m.get("brow_up_err") is not None or m.get("brow_down_err") is not None else ""))


# --------------------------------------------------------------------------- data
class Data:
    def __init__(self, data_dir, size, ipd_mm, val_session=True, play_dir=None, play_max=40000):
        self.data_dir = data_dir
        self.play_dir = play_dir
        self.play_max = play_max
        self.size = size
        self.ipd_mm = ipd_mm
        self.sessions = {}
        self.play = {}
        self.val_session = val_session

    def refresh(self):
        """Returns (new labelled images, new unlabelled play images)."""
        added = 0
        for folder in find_sessions(self.data_dir):
            sd = self.sessions.get(folder.name)
            if sd is None:
                sd = self.sessions[folder.name] = SessionData(folder, self.size, self.ipd_mm)
            added += sd.update()
        added_u = 0
        if self.play_dir:
            folders = find_sessions(self.play_dir)
            names = {f.name for f in folders}
            for gone in [n for n in self.play if n not in names]:
                del self.play[gone]
            for folder in folders:
                sd = self.play.get(folder.name)
                if sd is None:
                    sd = self.play[folder.name] = SessionData(folder, self.size, self.ipd_mm)
                added_u += sd.update()
        return added, added_u

    def unlabelled(self):
        """Images from normal use (no answers): newest first, capped."""
        ims, eyes = [], []
        for n in sorted(self.play, reverse=True):
            im, lb, _ = self.play[n].arrays()
            if len(im):
                ims.append(im)
                eyes.append(lb[:, 5])
            if sum(len(i) for i in ims) >= self.play_max:
                break
        if not ims:
            return np.zeros((0, self.size, self.size), np.uint8), np.zeros((0,), np.float32)
        return np.concatenate(ims)[:self.play_max], np.concatenate(eyes)[:self.play_max].astype(np.float32)

    def split(self, seed=0):
        """Train / validation arrays. Validation = the newest complete session if there are 2+,
        otherwise every 7th prompt (whole prompts, so near-identical frames don't leak)."""
        names = sorted(n for n, s in self.sessions.items() if s.images)
        arrs = {n: self.sessions[n].arrays() for n in names}
        val_names = []
        if self.val_session and len(names) >= 2:
            # only full sessions can be the test recording: short top-up sessions target the model's
            # weak spots, so they must always be trained on
            def full(n):
                m = self.sessions[n].meta
                return m.get("ended") and m.get("note") != "top-up" and len(self.sessions[n].images) > 15000
            done = [n for n in names if full(n)] or [n for n in names if self.sessions[n].meta.get("ended")] or names
            cand = done[-1] if len(done) >= 2 or done[-1] != names[-1] else names[-2]
            # only hold a whole session out if every kind of label it has also exists elsewhere
            # (otherwise e.g. the first session with eyebrow prompts would never be trained on)
            others = [arrs[n][1] for n in names if n != cand]
            ok = bool(others)
            if ok:
                rest = np.concatenate(others)
                for col in (2, 3, 4, 8, 9):
                    has_c = np.sum(arrs[cand][1][:, col] > 0.5) > 50
                    has_r = np.sum(rest[:, col] > 0.5) > 200
                    if has_c and not has_r:
                        ok = False
            if ok:
                val_names = [cand]
        tr, va = [], []
        for n in names:
            im, lb, gr = arrs[n]
            if n in val_names:
                va.append((im, lb))
            elif val_names:
                tr.append((im, lb))
            else:
                vm = (gr % 7) == 3
                tr.append((im[~vm], lb[~vm]))
                va.append((im[vm], lb[vm]))

        def cat(parts):
            if not parts:
                return np.zeros((0, self.size, self.size), np.uint8), np.zeros((0, 10), np.float32)
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        return cat(tr), cat(va), val_names


def balanced_weights(Y):
    """Sample rare things (closed eyes, squint, wide) more often so they get learned properly."""
    w = np.ones(len(Y), np.float64)
    op, sq, wd = Y[:, 2], Y[:, 3], Y[:, 4]
    groups = [np.nan_to_num(op, nan=1) < 0.3, (np.nan_to_num(op, nan=1) >= 0.3) & (np.nan_to_num(op, nan=1) < 0.8),
              np.nan_to_num(sq) > 0.3, np.nan_to_num(wd) > 0.3,
              np.nan_to_num(Y[:, 8]) > 0.3, np.nan_to_num(Y[:, 9]) > 0.3]
    n = len(Y)
    for g in groups:
        k = int(g.sum())
        if k:
            w[g] *= min(6.0, max(1.0, 0.12 * n / k))
    return w / w.sum()


# --------------------------------------------------------------------------- export
def export(model, out_dir, size, metrics, info, device):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    m = model.to("cpu").float()
    dummy = torch.zeros(1, 2, size, size)
    tmp = out_dir / "model.tmp.onnx"
    kwargs = dict(input_names=["input"], output_names=OUTPUTS,
                  dynamic_axes={k: {0: "n"} for k in ["input"] + OUTPUTS},
                  opset_version=17)
    try:
        torch.onnx.export(m, dummy, str(tmp), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(m, dummy, str(tmp), **kwargs)
    os.replace(tmp, out_dir / "model.onnx")
    meta = {"version": MODEL_VERSION, "input_size": size, "gaze_scale_deg": GAZE_SCALE,
            "right_eye_mirrored": True, "exported": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metrics": metrics, **info}
    tmpm = out_dir / "model_meta.tmp.json"
    tmpm.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmpm, out_dir / "model_meta.json")
    model.to(device)


def write_status(out_dir, **kw):
    try:
        p = Path(out_dir) / "train_status.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"time": time.time(), **kw}), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


# --------------------------------------------------------------------------- main loop
def train(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = out_dir / "stop_training"
    if stop_file.exists():
        stop_file.unlink()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Training on {torch.cuda.get_device_name(0)}", flush=True)
    else:
        print("Training on the CPU (slow). The GPU version of PyTorch isn't installed or no GPU found.", flush=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = Data(args.data, args.size, args.ipd, play_dir=args.play or None)
    if args.gentle and sys.platform == "win32":
        try:  # background mode: lower priority so games stay smooth
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass
    Xu = np.zeros((0, args.size, args.size), np.uint8)
    Eu = np.zeros((0,), np.float32)
    play_pending = 0
    model = EyeNet(args.width, args.size).to(device)
    ckpt_path = out_dir / "checkpoint.pt"          # best model so far (what model.onnx was made from)
    last_path = out_dir / "checkpoint_last.pt"     # latest weights, even if worse
    continued = False
    if ckpt_path.exists() and not args.fresh:
        try:
            ck = torch.load(ckpt_path, map_location=device)
            if ck.get("size") == args.size and ck.get("width") == args.width:
                own = model.state_dict()
                keep = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
                # new outputs (e.g. eyebrows): copy what fits from the old layer, the rest starts fresh
                for k, v in ck["model"].items():
                    if k in own and k not in keep and own[k].dim() == v.dim() and own[k].shape[1:] == v.shape[1:]:
                        t = own[k].clone()
                        t[:v.shape[0]] = v
                        keep[k] = t
                model.load_state_dict(keep, strict=False)
                continued = True
                print("Continuing from the last trained model.", flush=True)
        except Exception as exc:
            print(f"Couldn't load the old checkpoint ({exc}); starting fresh.", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    use_amp = device.type == "cuda"

    best = None
    last_export = 0.0
    epoch = 0
    steps_per_epoch = None
    total_epochs = args.epochs
    Xtr = Ytr = Xva = Yva = None
    need_split = True
    write_status(out_dir, state="loading", message="Loading recordings...")
    while True:
        if stop_file.exists():
            print("Stop requested.", flush=True)
            break
        new, new_u = data.refresh()
        play_pending += new_u
        if (new_u and len(Xu) == 0) or play_pending > 2000:
            Xu, Eu = data.unlabelled()
            if args.watch and play_pending > 2000 and epoch >= total_epochs - 1:
                total_epochs = epoch + args.play_epochs
            play_pending = 0
        if new or need_split:
            (Xtr, Ytr), (Xva, Yva), val_names = data.split()
            need_split = False
            if new:
                print(f"Loaded {new} new images. Training set: {label_summary(Ytr)}. "
                      f"Validation: {len(Yva)} images" + (f" (session {val_names[0]})" if val_names else ""),
                      flush=True)
            Etr, Eva = Ytr[:, 5].astype(np.float32), Yva[:, 5].astype(np.float32)
            weights = balanced_weights(Ytr) if len(Ytr) else None
            steps_per_epoch = max(20, min(400, len(Ytr) // args.batch_size))
            if new and args.watch:
                # more data arrived: keep training a while longer
                total_epochs = max(total_epochs, epoch + args.watch_epochs)
        if len(Ytr) < 200:
            write_status(out_dir, state="waiting", message="Waiting for recordings (need at least a few prompts)...")
            if not args.watch:
                print("Not enough recorded data to train. Record a session first.", flush=True)
                return 1
            time.sleep(3)
            continue

        # cosine learning rate over the planned epochs, restarted when new data comes in
        if best is None and continued and len(Yva):
            # the model we continue from is the one to beat: never replace it with something worse
            m0 = evaluate(model, Xva, Yva, Eva, device)
            best = score_of(m0)
            print("Current model: " + describe(m0), flush=True)
        frac = min(1.0, epoch / max(1, total_epochs))
        # fine-tuning an already good model: much gentler learning rate, short warm-up
        base_lr = args.lr * (0.25 if continued else 1.0)
        warm = min(1.0, (epoch + 1) / 3.0) if continued else 1.0
        lr = base_lr * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr

        model.train()
        t0 = time.perf_counter()
        sums = {}
        idx_all = rng.choice(len(Ytr), size=steps_per_epoch * args.batch_size, p=weights)
        for s in range(steps_per_epoch):
            t_step = time.perf_counter()
            idx = idx_all[s * args.batch_size:(s + 1) * args.batch_size]
            xb = torch.from_numpy(Xtr[idx]).to(device, non_blocking=True).float().unsqueeze(1) / 255.0
            yb = torch.from_numpy(Ytr[idx]).to(device, non_blocking=True)
            eb = torch.from_numpy(Etr[idx]).to(device, non_blocking=True)
            xb = augment(xb, args.aug)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(to_net(xb, eb))
            out = tuple(o.float() for o in out)
            loss, parts = losses(out, yb)
            if args.consistency > 0 and len(Xu) >= args.consistency_min:
                # images from normal use: two different distortions of the same picture should give the
                # same answer -> steadier tracking for headset positions / lighting not in the recordings
                iu = rng.integers(0, len(Xu), size=args.batch_size // 2)
                xu = torch.from_numpy(Xu[iu]).to(device).float().unsqueeze(1) / 255.0
                eu = torch.from_numpy(Eu[iu]).to(device)
                xa = to_net(augment(xu, args.aug * 0.3), eu)   # (augment outside autocast: plain floats)
                xs = to_net(augment(xu, args.aug), eu)
                model.eval()   # teacher pass must not change the BatchNorm statistics
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    ta = [o.float() for o in model(xa)]
                model.train()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    sb = [o.float() for o in model(xs)]
                lc = 10.0 * F.smooth_l1_loss(sb[0], ta[0], beta=0.05)
                for k in (2, 3, 4, 5, 6):
                    lc = lc + 2.0 * F.smooth_l1_loss(sb[k], ta[k], beta=0.1)
                loss = loss + args.consistency * lc
                parts["consistency"] = float(lc.detach())
            if not torch.isfinite(loss):
                continue   # never let one bad batch wreck the model
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            if args.gentle:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                time.sleep(min(0.5, 2.0 * (time.perf_counter() - t_step)))  # use ~1/3 of the GPU at most
        epoch += 1
        metrics = evaluate(model, Xva, Yva, Eva, device) if len(Yva) else {}
        dt = time.perf_counter() - t0
        msg = f"Round {epoch}/{total_epochs} ({dt:.1f}s): " + (describe(metrics) if metrics else "no validation data")
        print(msg, flush=True)
        score = score_of(metrics)
        early = (not continued) and epoch < min(8, total_epochs)   # a fresh model is poor at first
        improved = (not early) and (best is None or score < best * 0.995) and math.isfinite(score)
        if improved:
            best = score
            torch.save({"model": model.state_dict(), "size": args.size, "width": args.width}, ckpt_path)
        torch.save({"model": model.state_dict(), "size": args.size, "width": args.width}, last_path)

        done = epoch >= total_epochs
        now = time.perf_counter()
        every = args.export_every if args.watch else 0.0
        no_model = not (out_dir / "model.onnx").exists()
        if improved and (now - last_export > every or done or no_model):
            scores = phase_scores(model, Xva, Yva, Eva, device) if len(Yva) else {}
            skip = {"other", "brow_up", "brow_down", "slow_brow"}   # eyebrows are off
            weak = [p for p, v in sorted(scores.items(), key=lambda kv: -kv[1]) if v > 1.0 and p not in skip][:4]
            export(model, out_dir, args.size, metrics,
                   {"train_images": int(len(Ytr)), "val_images": int(len(Yva)), "epoch": epoch,
                    "sessions": sorted(data.sessions), "play_images": int(len(Xu)),
                    "phase_scores": scores, "weak_phases": weak}, device)
            last_export = now
            print("Saved model.onnx (live tracking picks it up automatically).", flush=True)
        write_status(out_dir, state="training", epoch=epoch, total_epochs=total_epochs, metrics=metrics,
                     message=msg)
        if done:
            if not args.watch:
                break
            write_status(out_dir, state="idle", epoch=epoch, total_epochs=total_epochs, metrics=metrics,
                         message="Up to date. Waiting for new recordings...")
            # wait for new data
            while not stop_file.exists():
                time.sleep(3)
                new, new_u = data.refresh()
                play_pending += new_u
                if new:
                    need_split = True
                    total_epochs = epoch + args.watch_epochs
                    print("New recordings found - training more.", flush=True)
                    break
                if play_pending >= args.play_min:
                    Xu, Eu = data.unlabelled()
                    play_pending = 0
                    total_epochs = epoch + args.play_epochs
                    print(f"Learning from {len(Xu)} images of normal use.", flush=True)
                    break
            else:
                print("Stop requested.", flush=True)
                break
    write_status(out_dir, state="done", epoch=epoch, message="Training finished.")
    print("Training finished.", flush=True)
    return 0


def main(argv=None):
    from .config import load_config, resolve_path
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(resolve_path(cfg["recorder"]["data_dir"])))
    ap.add_argument("--out", default=str(resolve_path(cfg["model"]["models_dir"])))
    ap.add_argument("--size", type=int, default=cfg["model"]["input_size"])
    ap.add_argument("--ipd", type=float, default=cfg["model"]["ipd_mm"])
    ap.add_argument("--epochs", type=int, default=cfg["train"]["epochs"])
    ap.add_argument("--watch-epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=cfg["train"]["batch_size"])
    ap.add_argument("--lr", type=float, default=cfg["train"]["lr"])
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--aug", type=float, default=1.0)
    ap.add_argument("--export-every", type=float, default=cfg["train"]["watch_export_every_s"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore the previous checkpoint")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--play", default=str(resolve_path(cfg["live"].get("play_dir", "data/play"))),
                    help="frames saved during normal use (no labels); '' to ignore")
    ap.add_argument("--consistency", type=float, default=0.0,
                    help="learning from play frames (experimental: it destabilised training, off for now)")
    ap.add_argument("--consistency-min", type=int, default=500)
    ap.add_argument("--play-min", type=int, default=4000, help="new play images before training again")
    ap.add_argument("--play-epochs", type=int, default=6)
    ap.add_argument("--gentle", action="store_true", help="background mode: low priority, ~1/3 GPU")
    args = ap.parse_args(argv)
    try:
        return train(args)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
