"""Step 2: train the base model on IoT-23 contour images (5 classes, 80:20 split).

    python train.py --model cz_resswin            # proposed Swin variant
    python train.py --model cz_resvit             # paper's ResNet+ViT
    python train.py --model swin|resnet|cnn|vit   # baselines
    python train.py --model cz_resswin --repr binary   # Table 10 ablation
    python train.py --model cz_resswin --cv 5          # Table 12 cross-validation
"""
import argparse
import json

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from czswin import config as C
from czswin import engine as E
from czswin.models import MODELS, build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cz_resswin", choices=list(MODELS))
    ap.add_argument("--repr", default="contour", choices=["contour", "binary"])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--bs", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--cv", type=int, default=0, help="k-fold CV on the training split")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    d = np.load(C.PROC_DIR / f"iot23_{a.repr}.npz")
    X, y = d["X"], d["y"]
    # 80:20 stratified split (1350 / 338 per class)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.SEED)
    run = C.RUNS_DIR / f"{a.model}_{a.repr}"
    run.mkdir(parents=True, exist_ok=True)
    np.savez(run / "split_idx.npz", n_train=len(ytr), n_test=len(yte))

    if a.cv:
        folds = []
        for k, (tr, va) in enumerate(StratifiedKFold(a.cv, shuffle=True, random_state=C.SEED).split(Xtr, ytr), 1):
            print(f"\n--- fold {k}/{a.cv}")
            m = build_model(a.model, len(C.IOT23_CLASSES), not a.no_pretrained)
            m = E.train(m, E.loader(Xtr[tr], ytr[tr], True, True, a.bs), E.loader(Xtr[va], ytr[va], False, bs=a.bs),
                        run / f"fold{k}", a.epochs, a.lr)
            lo, _, yy = E.predict(m, E.loader(Xtr[va], ytr[va], False, bs=a.bs), E.device())
            r = E.metrics(yy.numpy(), lo.argmax(1).numpy(), list(range(len(C.IOT23_CLASSES))))
            print({k2: round(v, 4) for k2, v in r.items() if k2 != "confusion"})
            folds.append(r)
        (run / "cv.json").write_text(json.dumps(folds, indent=2))
        return

    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=C.VAL_FRACTION, stratify=ytr, random_state=C.SEED)
    model = build_model(a.model, len(C.IOT23_CLASSES), not a.no_pretrained)
    print(f"{a.model}: {E.count_params(model):.2f}M params | train {len(ya)} val {len(yv)} test {len(yte)}")
    model = E.train(model, E.loader(Xa, ya, True, True, a.bs), E.loader(Xv, yv, False, bs=a.bs), run, a.epochs, a.lr)

    lo, feats, yy = E.predict(model, E.loader(Xte, yte, False, bs=a.bs), E.device())
    res = E.metrics(yy.numpy(), lo.argmax(1).numpy(), list(range(len(C.IOT23_CLASSES))))
    print("IoT-23 test:", {k: round(v, 4) for k, v in res.items() if k != "confusion"})
    (run / "iot23_test.json").write_text(json.dumps(res, indent=2))
    E.plot_confusion(res["confusion"], C.IOT23_CLASSES, run / "cm_iot23.png", f"{a.model} - IoT-23 ({a.repr})")

    # class embeddings (prototypes) for zero-shot matching, built from the training split
    _, ftr, ytr_t = E.predict(model, E.loader(Xtr, ytr, False, bs=a.bs), E.device())
    ftr = torch.nn.functional.normalize(ftr, dim=1)
    protos = torch.stack([ftr[ytr_t == c].mean(0) for c in range(len(C.IOT23_CLASSES))])
    torch.save(protos, run / "prototypes.pt")
    print(f"saved -> {run}")


if __name__ == "__main__":
    main()
