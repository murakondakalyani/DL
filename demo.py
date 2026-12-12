"""Live demo of the project (about 1 minute, uses the already-trained models, writes nothing).

    .venv\\Scripts\\python.exe demo.py                     # proposed model (CZ-ResCvT)
    .venv\\Scripts\\python.exe demo.py --model cz_resvit   # any other trained model
    .venv\\Scripts\\python.exe demo.py --train-demo        # also show 2 quick training epochs
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from czswin import config as C
from czswin import engine as E
from czswin.models import MODELS, build_model

NAMES = {"cnn": "CNN", "resnet": "ResNet-50", "swin": "Swin-T", "cz_resvit": "CZ-ResViT", "cvt": "CvT-13", "cz_rescvt": "CZ-ResCvT (proposed)",
         "cz_resswin": "CZ-ResSwin"}


def step(n, title):
    print(f"\n{'=' * 70}\n STEP {n}: {title}\n{'=' * 70}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cz_rescvt", choices=list(MODELS))
    ap.add_argument("--train-demo", action="store_true")
    a = ap.parse_args()
    dev = E.device()
    run = C.RUNS_DIR / f"{a.model}_contour"
    print(f"Device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})")

    # ------------------------------------------------------------------ 1. data
    step(1, "Contour-image datasets (built by prepare_data.py)")
    d = np.load(C.PROC_DIR / "iot23_contour.npz")
    X, y = d["X"], d["y"]
    print(f"IoT-23 (training set): {len(X)} images of shape {X.shape[1:]}")
    for i, c in enumerate(C.IOT23_CLASSES):
        print(f"   {c:10s} {int((y == i).sum())} images")
    for name in ("ciciot23", "iotid20"):
        z = np.load(C.PROC_DIR / f"{name}_contour.npz")
        print(f"{name:9s} (zero-day):  {len(z['y'])} images  "
              f"(benign {int((z['y'] == 0).sum())}, malicious {int((z['y'] == 1).sum())})")
    feats = json.loads((C.PROC_DIR / "iot23_features.json").read_text())
    print("IoT-23 top-15 RF-SHAP features:", ", ".join(feats["selected"]))

    # ------------------------------------------------------------------ 2. model
    step(2, f"Load trained model: {NAMES[a.model]}")
    model = build_model(a.model, len(C.IOT23_CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    model.to(dev).eval()
    print(f"Loaded {run / 'best.pt'}  ({E.count_params(model):.2f} M parameters)")

    # ------------------------------------------------------------------ 3. IoT-23 test
    step(3, "IoT-23 test set (same 80:20 split as training)")
    _, Xte, _, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.SEED)
    t = time.perf_counter()
    lo, _, yy = E.predict(model, E.loader(Xte, yte, False), dev)
    dt = time.perf_counter() - t
    pred = lo.argmax(1).numpy()
    r = E.metrics(yy.numpy(), pred, list(range(5)))
    print(f"{len(yte)} test images classified in {dt:.1f} s")
    print(f"Accuracy {r['accuracy']:.4f} | Precision {r['precision']:.4f} | Recall {r['recall']:.4f} | "
          f"F1 {r['f1']:.4f}")
    print("\nPer-class recall:")
    cm = np.array(r["confusion"])
    for i, c in enumerate(C.IOT23_CLASSES):
        print(f"   {c:10s} {cm[i, i] / cm[i].sum():6.1%}")

    print("\nFive random test images:")
    probs = F.softmax(lo, 1).numpy()
    rng = np.random.default_rng(int(time.time()))
    for i in rng.choice(len(yte), 5, replace=False):
        ok = "correct" if pred[i] == yte[i] else "WRONG"
        print(f"   true {C.IOT23_CLASSES[yte[i]]:10s} -> predicted {C.IOT23_CLASSES[pred[i]]:10s} "
              f"({probs[i, pred[i]]:.0%} confidence)  {ok}")

    # ------------------------------------------------------------------ 4. zero-day
    step(4, "Zero-shot zero-day test (model never saw these datasets)")
    protos = torch.load(run / "prototypes.pt")
    for name in ("ciciot23", "iotid20"):
        z = np.load(C.PROC_DIR / f"{name}_contour.npz")
        lo, f, yz = E.predict(model, E.loader(z["X"], z["y"], False), dev)
        yz = yz.numpy()
        soft = (lo.argmax(1) != 0).long().numpy()
        proto = ((F.normalize(f, dim=1) @ protos.T).argmax(1) != 0).long().numpy()
        for rule, p in (("softmax  ", soft), ("prototype", proto)):
            m = E.metrics(yz, p, [0, 1])
            print(f"   {name:9s} [{rule}] accuracy {m['accuracy']:.4f}  F1 {m['f1']:.4f}")

    # ------------------------------------------------------------------ 5. optional training
    if a.train_demo:
        step(5, "Training demo: 2 epochs on 20% of the training data (fresh model)")
        Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.SEED)
        Xs, Xv, ys, yv = train_test_split(Xtr, ytr, train_size=0.2, test_size=0.05, stratify=ytr,
                                          random_state=C.SEED)
        fresh = build_model(a.model, 5, pretrained=True)
        tmp = C.RUNS_DIR / "_demo_tmp"
        E.train(fresh, E.loader(Xs, ys, True, True), E.loader(Xv, yv, False), tmp, epochs=2)
        print("(This was only a demonstration. The real models were trained for 30 epochs on all data.)")

    # ------------------------------------------------------------------ 6. summary
    step(6 if a.train_demo else 5, "Saved results for all five models")
    print(f"{'Model':20s} {'IoT-23 acc':>10s} {'CIC IoT 2023':>13s} {'IoTID20':>9s}")
    for m in MODELS:
        p = C.RUNS_DIR / f"{m}_contour"
        if not (p / "zero_day.json").exists():
            continue
        it = json.loads((p / "iot23_test.json").read_text())
        zd = json.loads((p / "zero_day.json").read_text())
        print(f"{NAMES.get(m, m):20s} {it['accuracy']:10.4f} {zd['ciciot23']['softmax']['accuracy']:13.4f} "
              f"{zd['iotid20']['softmax']['accuracy']:9.4f}")
    print("\nDemo finished.")


if __name__ == "__main__":
    main()
