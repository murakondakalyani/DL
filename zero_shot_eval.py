"""Step 3: zero-shot zero-day testing (Section IV-B-2).

The IoT-23 base model is applied unchanged to CIC IoT 2023 and IoTID20 contour images.
Two inference rules are reported:
  * softmax  - 5-class prediction; DDoS/Mirai/Recon/Web-based -> "Malicious"
  * prototype - cosine similarity to the IoT-23 class embeddings (Section III-C),
                nearest class mapped to Benign / Malicious

    python zero_shot_eval.py --model cz_resswin
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from czswin import config as C
from czswin import engine as E
from czswin.models import MODELS, build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cz_resswin", choices=list(MODELS))
    ap.add_argument("--repr", default="contour")
    ap.add_argument("--datasets", nargs="*", default=["ciciot23", "iotid20"])
    a = ap.parse_args()

    run = C.RUNS_DIR / f"{a.model}_{a.repr}"
    dev = E.device()
    model = build_model(a.model, len(C.IOT23_CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    model.to(dev).eval()
    protos = torch.load(run / "prototypes.pt")
    benign_idx = C.IOT23_CLASSES.index("Benign")

    summary = {}
    for name in a.datasets:
        d = np.load(C.PROC_DIR / f"{name}_{a.repr}.npz")
        lo, feats, y = E.predict(model, E.loader(d["X"], d["y"], False), dev)
        y = y.numpy()
        soft = (lo.argmax(1) != benign_idx).long().numpy()
        sim = F.normalize(feats, dim=1) @ protos.T
        proto = (sim.argmax(1) != benign_idx).long().numpy()
        res = {"softmax": E.metrics(y, soft, [0, 1]), "prototype": E.metrics(y, proto, [0, 1]),
               "predicted_iot23_class_hist": np.bincount(lo.argmax(1).numpy(), minlength=5).tolist()}
        summary[name] = res
        for rule in ("softmax", "prototype"):
            r = res[rule]
            print(f"{name:9s} [{rule:9s}] acc {r['accuracy']:.4f}  P {r['precision']:.4f}  "
                  f"R {r['recall']:.4f}  F1 {r['f1']:.4f}")
            E.plot_confusion(r["confusion"], ["Benign", "Malicious"], run / f"cm_zeroday_{name}_{rule}.png",
                             f"{a.model} zero-day {name} ({rule})")
    (run / "zero_day.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
