"""Train a Siamese signature verification model and export it to ONNX."""
import argparse
import json
import random
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import functional as TF

from preprocess import load_ink, to_tensor

SEED = 42
DEFAULTS = {"lr": 1e-4, "dropout": 0.3, "embedding": 128, "extra_layer": False}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NAME = re.compile(r"(original|forgeries)_(\d+)_(\d+)\.(png|jpg|jpeg|tif)$", re.I)


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def index_data(root):
    """Returns {person: {'original': [paths], 'forgeries': [paths]}}."""
    people, seen = {}, set()
    for path in sorted(Path(root).rglob("*")):
        m = NAME.search(path.name)
        if not m or path.name.lower() in seen:  # skip duplicated folders
            continue
        seen.add(path.name.lower())
        person = people.setdefault(int(m[2]), {"original": [], "forgeries": []})
        person[m[1].lower()].append(str(path))
    if len(people) < 10:
        raise SystemExit(f"Found only {len(people)} people in '{root}'. See README.")
    return people


def split_people(people):
    """Split by person, so test signers are never seen in training."""
    ids = sorted(people)
    random.Random(SEED).shuffle(ids)
    n_test = max(1, round(len(ids) * 0.15))
    n_val = max(1, round(len(ids) * 0.13))
    return ids[n_test + n_val:], ids[n_test:n_test + n_val], ids[:n_test]


def make_pairs(people, ids, per_person, seed):
    """Balanced pairs: 1 = both genuine, 0 = genuine + forgery."""
    rng = random.Random(seed)
    pairs = []
    for pid in ids:
        real, fake = people[pid]["original"], people[pid]["forgeries"]
        pos = list(combinations(real, 2))
        neg = [(r, f) for r in real for f in fake]
        n = min(per_person, len(pos), len(neg))
        pairs += [(a, b, 1.0) for a, b in rng.sample(pos, n)]
        pairs += [(a, b, 0.0) for a, b in rng.sample(neg, n)]
    rng.shuffle(pairs)
    return pairs


class Pairs(Dataset):
    cache = {}

    def __init__(self, pairs, augment=False):
        self.pairs, self.augment = pairs, augment

    def __len__(self):
        return len(self.pairs)

    def image(self, path):
        if path not in self.cache:
            self.cache[path] = load_ink(path)
        ink = self.cache[path]
        if self.augment:
            img = TF.affine(Image.fromarray(ink), angle=random.uniform(-5, 5),
                            translate=[random.randint(-8, 8), random.randint(-8, 8)],
                            scale=random.uniform(0.92, 1.08), shear=[0.0])
            ink = np.asarray(img)
        return torch.from_numpy(to_tensor(ink))

    def __getitem__(self, i):
        a, b, y = self.pairs[i]
        return self.image(a), self.image(b), torch.tensor(y)


class Siamese(nn.Module):
    def __init__(self, dropout, embedding, extra_layer, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, embedding))
        layers = []
        if extra_layer:
            layers += [nn.Linear(embedding, 64), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(64 if extra_layer else embedding, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, a, b):
        diff = torch.abs(self.backbone(a) - self.backbone(b))
        return self.head(diff).squeeze(1)


@torch.no_grad()
def predict_pairs(model, loader):
    model.eval()
    probs, labels = [], []
    for a, b, y in loader:
        probs += torch.sigmoid(model(a.to(DEVICE), b.to(DEVICE))).cpu().tolist()
        labels += y.tolist()
    return np.array(labels), np.array(probs)


def eer_threshold(labels, probs):
    fpr, tpr, thr = roc_curve(labels, probs)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2), float(min(thr[i], 1.0))


def fit(people, params, epochs, per_person=80, batch_size=32, pretrained=True):
    """Train and return the model from the epoch with the best validation AUC."""
    seed_everything()
    train_ids, val_ids, _ = split_people(people)
    val_dl = DataLoader(Pairs(make_pairs(people, val_ids, 100, SEED)), batch_size)
    model = Siamese(params["dropout"], params["embedding"], params["extra_layer"], pretrained).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        train_pairs = make_pairs(people, train_ids, per_person, SEED + epoch)
        train_dl = DataLoader(Pairs(train_pairs, augment=True), batch_size, shuffle=True)
        model.train()
        total = 0.0
        for a, b, y in train_dl:
            optimizer.zero_grad()
            loss = loss_fn(model(a.to(DEVICE), b.to(DEVICE)), y.to(DEVICE))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        auc = roc_auc_score(*predict_pairs(model, val_dl))
        history.append({"epoch": epoch + 1, "loss": total / len(train_pairs), "val_auc": auc})
        print(f"epoch {epoch + 1}: loss={history[-1]['loss']:.4f} val_auc={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


def export(model, threshold, out):
    out.mkdir(exist_ok=True)
    model.eval().cpu()
    torch.save(model.state_dict(), out / "model.pt")
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(model, (dummy, dummy), str(out / "model.onnx"),
                      input_names=["a", "b"], output_names=["logit"],
                      dynamic_axes={"a": {0: "n"}, "b": {0: "n"}, "logit": {0: "n"}},
                      opset_version=17, dynamo=False)
    (out / "meta.json").write_text(json.dumps({"threshold": threshold}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--per-person", type=int, default=80)
    p.add_argument("--no-pretrained", action="store_true", help="for quick tests only")
    args = p.parse_args()

    people = index_data(args.data)
    params = dict(DEFAULTS)
    if Path("best_params.json").exists():
        params.update(json.loads(Path("best_params.json").read_text()))
    print("Device:", DEVICE, "| params:", params)

    model, _ = fit(people, params, args.epochs, args.per_person,
                   pretrained=not args.no_pretrained)
    _, val_ids, test_ids = split_people(people)
    val_dl = DataLoader(Pairs(make_pairs(people, val_ids, 100, SEED)), 32)
    test_dl = DataLoader(Pairs(make_pairs(people, test_ids, 100, SEED)), 32)
    _, threshold = eer_threshold(*predict_pairs(model, val_dl))
    labels, probs = predict_pairs(model, test_dl)
    eer, _ = eer_threshold(labels, probs)
    print(f"TEST auc={roc_auc_score(labels, probs):.4f} eer={eer:.4f} "
          f"accuracy={((probs >= threshold) == labels).mean():.4f}")
    export(model, threshold, Path("model"))
    print("Saved to model/")


if __name__ == "__main__":
    main()
