#!/usr/bin/env python3
"""
LSI Design Contest 2027 - CNN 4 kelas (cat, dog, deer, horse), input 32x32.

Alur:
  1. Training float (Conv+BN+ReLU)           -> out/float.pt
  2. Lipat BatchNorm ke Conv, kalibrasi skala aktivasi
  3. QAT int8 (fake-quant, STE)               -> out/qat.pt
  4. Golden model integer (acuan untuk Verilog) + cek akurasi
  5. Export bobot .mem, quant_params.json, test vector

Pemakaian:
  pip install torch torchvision numpy pillow
  python train_cnn4.py --epochs 40 --qat-epochs 15
  python train_cnn4.py --extra-data foto_latih/     # foto tambahan untuk training
  python train_cnn4.py --val-dir foto_uji/          # foto untuk evaluasi saja
  (folder: cat/ dog/ deer/ horse/ ; foto_latih dan foto_uji harus berbeda)

Konvensi kuantisasi (harus sama persis di hardware):
  - Input   : x_q = piksel(0..255) - 128  -> int8, skala 1/128
  - Bobot   : int8 simetris (-127..127), 1 skala per layer
  - Bias    : int32, skala = s_in * s_w
  - Aktivasi: setelah ReLU, 0..127 (int8 non-negatif), 1 skala per layer
  - Requant : y = clip((acc*m + (1 << (shift-1))) >> shift, 0, 127)
              (acc int32, m 15-bit unsigned, perkalian butuh ~40 bit)
  - Padding : nol pada domain integer (x_q = 0)
  - Layer FC: tanpa requant/ReLU, keluaran int32, lalu argmax
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["cat", "dog", "deer", "horse"]
CIFAR_IDX = {3: 0, 5: 1, 4: 2, 7: 3}  # indeks CIFAR-10: cat, dog, deer, horse
CONV_CFG = [(3, 16), (16, 16), (16, 32), (32, 32), (32, 64)]
POOL_AFTER = {1, 3, 4}  # conv ke-(0-based) yang diikuti MaxPool 2x2
FC_IN = 64 * 4 * 4
INPUT_ZP = 128
INPUT_SCALE = 1.0 / 128
ACT_MAX = 127
ACT_PCT = 0.9995  # persentil untuk kalibrasi skala aktivasi


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_cifar4(root):
    from torchvision.datasets import CIFAR10

    out = {}
    for split, is_train in (("train", True), ("test", False)):
        ds = CIFAR10(root, train=is_train, download=True)
        data = np.asarray(ds.data)  # N,32,32,3 uint8
        tgt = np.asarray(ds.targets)
        keep = np.isin(tgt, list(CIFAR_IDX.keys()))
        x = torch.from_numpy(data[keep]).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor([CIFAR_IDX[int(t)] for t in tgt[keep]])
        out[split] = (x, y)
    return out


def load_image_32(path):
    """Center-crop persegi lalu resize 32x32 (LANCZOS).
    Pakai fungsi yang SAMA di sistem demo agar preprocessing konsisten."""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((32, 32), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)  # 32,32,3


def load_extra(folder):
    xs, ys = [], []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for ci, name in enumerate(CLASSES):
        for p in sorted((Path(folder) / name).glob("*")):
            if p.suffix.lower() in exts:
                xs.append(load_image_32(p))
                ys.append(ci)
    if not xs:
        return None
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()
    return x, torch.tensor(ys)


def prep(x_pixel):
    """Piksel float 0..255 -> input model. Tepat sama dengan x_q/128."""
    return (x_pixel - INPUT_ZP) / 128.0


def augment(xb):
    """xb: float piksel (B,3,32,32). Hasil tetap di grid integer 0..255."""
    B = xb.shape[0]
    dev = xb.device
    flip = torch.rand(B, device=dev) < 0.5
    xb = torch.where(flip.view(B, 1, 1, 1), xb.flip(3), xb)
    pad = F.pad(xb, (4, 4, 4, 4), mode="replicate")
    dx = torch.randint(0, 9, (B,)).tolist()
    dy = torch.randint(0, 9, (B,)).tolist()
    xb = torch.stack([pad[i, :, dy[i]:dy[i] + 32, dx[i]:dx[i] + 32] for i in range(B)])
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25)  # kontras
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(-25, 25)  # kecerahan
    xb = (xb - 128) * c + 128 + b
    return xb.round().clamp(0, 255)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class FloatNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(i, o, 3, padding=1, bias=False) for i, o in CONV_CFG])
        self.bns = nn.ModuleList([nn.BatchNorm2d(o) for _, o in CONV_CFG])
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(FC_IN, 4)

    def forward(self, x):
        for i, (c, b) in enumerate(zip(self.convs, self.bns)):
            x = F.relu(b(c(x)))
            if i in POOL_AFTER:
                x = F.max_pool2d(x, 2)
        return self.fc(self.drop(x.flatten(1)))  # flatten urutan (C,H,W)


def ste_round(x):
    return (x.round() - x).detach() + x


def fq_weight(w):
    s = w.detach().abs().max().clamp(min=1e-8) / 127
    return ste_round(w / s).clamp(-127, 127) * s


def fq_act(x, s):
    return ste_round(x / s).clamp(0, ACT_MAX) * s


def pct(x, q=ACT_PCT):
    f = x.detach().flatten()
    if f.numel() > 1_000_000:
        f = f[torch.randint(0, f.numel(), (1_000_000,), device=f.device)]
    return torch.quantile(f.float(), q).item()


class QNet(nn.Module):
    """Model hasil lipat BN (Conv + bias), dengan fake-quant untuk QAT."""

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(i, o, 3, padding=1, bias=True) for i, o in CONV_CFG])
        self.fc = nn.Linear(FC_IN, 4)
        self.register_buffer("act_scale", torch.ones(len(CONV_CFG)))
        self.quant = True
        self.calib = False
        self.last_stats = []

    def forward(self, x):
        stats = []
        for i, c in enumerate(self.convs):
            w = fq_weight(c.weight) if self.quant else c.weight
            x = F.relu(F.conv2d(x, w, c.bias, padding=1))
            if self.calib:
                stats.append(pct(x))
            elif self.quant:
                x = fq_act(x, self.act_scale[i])
            if i in POOL_AFTER:
                x = F.max_pool2d(x, 2)
        w = fq_weight(self.fc.weight) if self.quant else self.fc.weight
        out = F.linear(x.flatten(1), w, self.fc.bias)
        self.last_stats = stats
        return out


@torch.no_grad()
def fold(fnet):
    q = QNet()
    for i, (c, b) in enumerate(zip(fnet.convs, fnet.bns)):
        k = b.weight / torch.sqrt(b.running_var + b.eps)
        q.convs[i].weight.copy_(c.weight * k.view(-1, 1, 1, 1))
        q.convs[i].bias.copy_(b.bias - b.running_mean * k)
    q.fc.load_state_dict(fnet.fc.state_dict())
    return q


@torch.no_grad()
def calibrate(q, train, dev, nbatch=20, bs=500):
    X, _ = train
    q.eval()
    q.calib = True
    idx = torch.randperm(len(X))[: nbatch * bs]
    acc = torch.zeros(len(CONV_CFG))
    n = 0
    for i in range(0, len(idx), bs):
        xb = prep(X[idx[i:i + bs]].to(dev).float())
        q(xb)
        acc += torch.tensor(q.last_stats)
        n += 1
    q.calib = False
    q.act_scale.copy_((acc / n).clamp(min=1e-6) / ACT_MAX)


# ----------------------------------------------------------------------------
# Training / evaluasi
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict(model, X, dev, bs=1000):
    model.eval()
    preds = []
    for i in range(0, len(X), bs):
        xb = prep(X[i:i + bs].to(dev).float())
        preds.append(model(xb).argmax(1).cpu())
    return torch.cat(preds)


def evaluate(model, X, Y, dev):
    return (predict(model, X, dev) == Y).float().mean().item()


def fit(model, train, test, epochs, lr, dev, bs, tag, wd):
    X, Y = train
    Xd, Yd = X.to(dev), Y.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(X) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=dev)
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb = prep(augment(Xd[idx].float()))
            loss = F.cross_entropy(model(xb), Yd[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        acc = evaluate(model, test[0], test[1], dev)
        print(f"[{tag}] epoch {ep + 1:3d}/{epochs}  loss {tot / len(X):.4f}  test acc {acc * 100:.2f}%")


# ----------------------------------------------------------------------------
# Parameter integer + golden model
# ----------------------------------------------------------------------------
def quant_multiplier(M, bits=15):
    e = math.floor(math.log2(M))
    shift = (bits - 1) - e  # m berada di [2^(bits-1), 2^bits)
    m = round(M * 2 ** shift)
    if m >= 2 ** bits:
        m >>= 1
        shift -= 1
    return int(m), int(shift)


@torch.no_grad()
def derive_params(q):
    q = q.cpu()
    layers = []
    s_in = INPUT_SCALE
    for i, c in enumerate(q.convs):
        w = c.weight.detach().double()
        b = c.bias.detach().double()
        s_w = w.abs().max().item() / 127
        wq = torch.round(w / s_w).clamp(-127, 127).to(torch.int64)
        bq = torch.round(b / (s_in * s_w)).to(torch.int64)
        assert bq.abs().max() < 2 ** 31, "bias melebihi int32"
        s_out = float(q.act_scale[i])
        M = s_in * s_w / s_out
        m, shift = quant_multiplier(M)
        layers.append(dict(type="conv", w=wq, b=bq, m=m, shift=shift,
                           pool=(i in POOL_AFTER), s_in=s_in, s_w=s_w,
                           s_out=s_out, M=M))
        s_in = s_out
    w = q.fc.weight.detach().double()
    b = q.fc.bias.detach().double()
    s_w = w.abs().max().item() / 127
    wq = torch.round(w / s_w).clamp(-127, 127).to(torch.int64)
    bq = torch.round(b / (s_in * s_w)).to(torch.int64)
    layers.append(dict(type="fc", w=wq, b=bq, s_in=s_in, s_w=s_w))
    return layers


def golden_forward(xq, layers):
    """xq: tensor int (B,3,32,32), nilai -128..127.
    Aritmetika integer eksak (float64 aman untuk bilangan bulat < 2^53).
    Return: (logits int64, daftar keluaran tiap layer; conv = setelah pool)."""
    x = xq.double()
    outs = []
    logits = None
    for L in layers:
        if L["type"] == "conv":
            acc = F.conv2d(x, L["w"].double(), padding=1)
            acc = (acc + L["b"].double().view(1, -1, 1, 1)).round().long()
            y = (acc * L["m"] + (1 << (L["shift"] - 1))) >> L["shift"]
            y = y.clamp(0, ACT_MAX)
            if L["pool"]:
                y = F.max_pool2d(y.double(), 2).long()
            outs.append(y)
            x = y.double()
        else:
            acc = F.linear(x.flatten(1), L["w"].double()) + L["b"].double()
            logits = acc.round().long()
            outs.append(logits)
    return logits, outs


def golden_predict(X, layers, bs=500):
    preds = []
    for i in range(0, len(X), bs):
        xq = X[i:i + bs].long() - INPUT_ZP
        logits, _ = golden_forward(xq, layers)
        preds.append(logits.argmax(1))
    return torch.cat(preds)


def confusion(pred, y):
    cm = torch.zeros(4, 4, dtype=torch.long)
    for t, p in zip(y.tolist(), pred.tolist()):
        cm[t, p] += 1
    return cm


def class_metrics(cm):
    """cm: baris = kelas benar, kolom = prediksi.
    precision = TP / jumlah prediksi kelas itu, recall = TP / jumlah data asli kelas itu."""
    cm = cm.double()
    tp = cm.diag()
    prec = tp / cm.sum(0).clamp(min=1)
    rec = tp / cm.sum(1).clamp(min=1)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-12)
    res = {c: dict(precision=prec[i].item(), recall=rec[i].item(),
                   f1=f1[i].item(), support=int(cm.sum(1)[i].item()))
           for i, c in enumerate(CLASSES)}
    res["macro_avg"] = dict(precision=prec.mean().item(), recall=rec.mean().item(),
                            f1=f1.mean().item())
    res["accuracy"] = (tp.sum() / cm.sum()).item()
    return res


def print_metrics(m, title):
    print(f"\n{title}")
    print(f"{'kelas':>8} {'precision':>10} {'recall':>8} {'f1':>8} {'jumlah':>8}")
    for c in CLASSES:
        r = m[c]
        print(f"{c:>8} {r['precision'] * 100:9.2f}% {r['recall'] * 100:7.2f}% "
              f"{r['f1'] * 100:7.2f}% {r['support']:8d}")
    a = m["macro_avg"]
    print(f"{'macro':>8} {a['precision'] * 100:9.2f}% {a['recall'] * 100:7.2f}% "
          f"{a['f1'] * 100:7.2f}%")
    print(f"akurasi total: {m['accuracy'] * 100:.2f}%")


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def write_mem(path, arr, bits):
    mask = (1 << bits) - 1
    digits = bits // 4
    with open(path, "w") as f:
        for v in arr.flatten().tolist():
            f.write(f"{v & mask:0{digits}x}\n")


def export(layers, out, X, Y, n_per_class=3, n_layer_dump=3):
    out = Path(out)
    (out / "testvec").mkdir(parents=True, exist_ok=True)
    meta = dict(
        classes=CLASSES, input_zero_point=INPUT_ZP, input_scale=INPUT_SCALE,
        act_max=ACT_MAX,
        notes=("bobot conv urutan [out][in][ky][kx]; fc [kelas][C*H*W] dengan "
               "flatten (C,H,W); .mem = hex two's complement satu nilai per baris; "
               "requant: clip((acc*m + (1<<(shift-1))) >> shift, 0, 127)"),
        layers=[])
    for i, L in enumerate(layers):
        name = f"conv{i + 1}" if L["type"] == "conv" else "fc"
        write_mem(out / f"{name}_w.mem", L["w"], 8)
        write_mem(out / f"{name}_b.mem", L["b"], 32)
        entry = dict(name=name, type=L["type"], w_shape=list(L["w"].shape),
                     s_in=L["s_in"], s_w=L["s_w"])
        if L["type"] == "conv":
            entry.update(m=L["m"], shift=L["shift"], pool=L["pool"],
                         s_out=L["s_out"], M_real=L["M"])
        meta["layers"].append(entry)
    with open(out / "quant_params.json", "w") as f:
        json.dump(meta, f, indent=2)

    # test vector: n_per_class gambar tiap kelas
    sel = []
    for c in range(4):
        sel += (Y == c).nonzero().flatten()[:n_per_class].tolist()
    expected = []
    for k, idx in enumerate(sel):
        xq = X[idx:idx + 1].long() - INPUT_ZP
        logits, outs = golden_forward(xq, layers)
        write_mem(out / "testvec" / f"img{k}.mem", xq, 8)
        if k < n_layer_dump:
            for j, o in enumerate(outs):
                bits = 32 if j == len(outs) - 1 else 8
                write_mem(out / "testvec" / f"img{k}_layer{j + 1}.mem", o, bits)
        expected.append(dict(k=k, test_index=idx, label=CLASSES[int(Y[idx])],
                             pred=CLASSES[int(logits.argmax(1))],
                             logits=logits.flatten().tolist()))
    with open(out / "testvec" / "expected.json", "w") as f:
        json.dump(expected, f, indent=2)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="./out")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--qat-epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--qat-lr", type=float, default=2e-4)
    ap.add_argument("--extra-data", default=None,
                    help="folder dengan subfolder cat/ dog/ deer/ horse/")
    ap.add_argument("--val-dir", default=None,
                    help="folder foto sendiri (cat/ dog/ deer/ horse/) HANYA untuk evaluasi, "
                         "jangan dicampur dengan --extra-data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                       else ("cpu" if args.device == "auto" else args.device))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("device:", dev)

    cifar = load_cifar4(args.data)
    train, test = cifar["train"], cifar["test"]
    if args.extra_data:
        ex = load_extra(args.extra_data)
        if ex is not None:
            train = (torch.cat([train[0], ex[0]]), torch.cat([train[1], ex[1]]))
            print(f"data tambahan: {len(ex[0])} gambar")
    print(f"train {len(train[0])}, test {len(test[0])}")

    # 1. float
    fnet = FloatNet().to(dev)
    fit(fnet, train, test, args.epochs, args.lr, dev, args.bs, "float", wd=5e-4)
    acc_float = evaluate(fnet, *test, dev)
    torch.save(fnet.state_dict(), out / "float.pt")

    # 2. lipat BN + kalibrasi
    q = fold(fnet.cpu()).to(dev)
    q.quant = False
    acc_fold = evaluate(q, *test, dev)  # harus ~ acc_float
    q.quant = True
    calibrate(q, train, dev)
    acc_ptq = evaluate(q, *test, dev)
    print(f"float {acc_float * 100:.2f}% | fold BN {acc_fold * 100:.2f}% | int8 tanpa QAT {acc_ptq * 100:.2f}%")

    # 3. QAT
    fit(q, train, test, args.qat_epochs, args.qat_lr, dev, args.bs, "qat", wd=0.0)
    acc_qat = evaluate(q, *test, dev)
    pred_qat = predict(q, test[0], dev)
    torch.save(q.state_dict(), out / "qat.pt")

    # 4. golden integer
    layers = derive_params(q)
    for i, L in enumerate(layers[:-1]):
        print(f"conv{i + 1}: m={L['m']} shift={L['shift']} M={L['M']:.6f}")
    pred_g = golden_predict(test[0], layers)
    acc_golden = (pred_g == test[1]).float().mean().item()
    agree = (pred_g == pred_qat).float().mean().item()
    cm = confusion(pred_g, test[1])
    print(f"QAT {acc_qat * 100:.2f}% | golden int8 {acc_golden * 100:.2f}% | "
          f"golden vs QAT sama {agree * 100:.2f}%")
    print("confusion matrix golden (baris=benar, kolom=prediksi):", CLASSES)
    print(cm)
    metrics_test = class_metrics(cm)
    print_metrics(metrics_test, "Metrik per kelas - test set CIFAR-10 (golden int8)")

    metrics_val = None
    cm_val = None
    if args.val_dir:
        val = load_extra(args.val_dir)
        if val is None:
            print(f"PERINGATAN: tidak ada gambar di {args.val_dir}")
        else:
            pred_v = golden_predict(val[0], layers)
            cm_val = confusion(pred_v, val[1])
            metrics_val = class_metrics(cm_val)
            print(f"\nconfusion matrix foto sendiri ({len(val[0])} gambar):", CLASSES)
            print(cm_val)
            print_metrics(metrics_val, "Metrik per kelas - foto sendiri (golden int8)")

    # 5. export
    export(layers, out, test[0], test[1])
    with open(out / "results.json", "w") as f:
        json.dump(dict(acc_float=acc_float, acc_fold_bn=acc_fold, acc_ptq=acc_ptq,
                       acc_qat=acc_qat, acc_golden_int8=acc_golden,
                       agree_golden_qat=agree, confusion=cm.tolist(),
                       metrics_test=metrics_test,
                       confusion_val=(cm_val.tolist() if cm_val is not None else None),
                       metrics_val=metrics_val,
                       classes=CLASSES), f, indent=2)
    print("selesai. File ada di", out.resolve())


if __name__ == "__main__":
    main()