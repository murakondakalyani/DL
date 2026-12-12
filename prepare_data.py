"""Step 1: raw CSV/Zeek logs -> contour-image arrays in data/processed/*.npz.

    python prepare_data.py                       # all three datasets, contour images
    python prepare_data.py --only iot23 --repr binary   # binary-image ablation (Table 10)
"""
import argparse
import json

import numpy as np

from czswin import config as C
from czswin import data as D


def process(name, spec, representation):
    print(f"\n=== {name} ({spec['kind']}) from {spec['path']}")
    if spec["kind"] == "train":
        df = D.load_iot23_archive(spec["path"], spec["per_file_cap"], spec["total_cap"])
    else:
        df = D.load_dataset(spec["path"], spec.get("max_rows_per_file"))
    print(f"  raw shape {df.shape}")

    if spec["kind"] == "train":
        y_str = D.iot23_labels(df)
        keep = y_str.notna()
        df, y_str = df[keep], y_str[keep]
        y = y_str.map({c: i for i, c in enumerate(C.IOT23_CLASSES)}).to_numpy()
        n_per_class = C.IOT23_IMAGES_PER_CLASS
        print("  class counts:", y_str.value_counts().to_dict())
    else:
        y = D.binary_labels(df).to_numpy()
        n_per_class = C.ZERO_DAY_IMAGES_PER_CLASS
        print("  benign/malicious rows:", np.bincount(y).tolist())

    X = D.clean_and_encode(df)
    print(f"  {X.shape[1]} usable features after cleaning")
    feats, ranking, method = D.select_features_rf_shap(X, y)
    print(f"  {method} top-{C.N_FEATURES}: {feats}")
    Xn = D.minmax(X[feats])

    imgs, labels = D.build_images(Xn, y, n_per_class, representation)
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    out = C.PROC_DIR / f"{name}_{representation}.npz"
    np.savez(out, X=imgs, y=labels)
    (C.PROC_DIR / f"{name}_features.json").write_text(json.dumps(
        {"method": method, "selected": feats,
         "ranking": {k: float(v) for k, v in ranking.items()}}, indent=2))
    # save a preview grid
    try:
        import matplotlib.pyplot as plt
        cls = np.unique(labels)
        fig, ax = plt.subplots(len(cls), 4, figsize=(8, 2 * len(cls)))
        ax = np.atleast_2d(ax)
        for i, c in enumerate(cls):
            for j, k in enumerate(np.where(labels == c)[0][:4]):
                ax[i, j].imshow(imgs[k]); ax[i, j].axis("off")
            names = C.IOT23_CLASSES if spec["kind"] == "train" else ["Benign", "Malicious"]
            ax[i, 0].set_title(names[c], fontsize=8, loc="left")
        fig.tight_layout(); fig.savefig(C.PROC_DIR / f"{name}_{representation}_preview.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("  preview skipped:", e)
    print(f"  saved {imgs.shape} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(C.DATASETS))
    ap.add_argument("--repr", default="contour", choices=["contour", "binary"])
    a = ap.parse_args()
    for n in a.only:
        process(n, C.DATASETS[n], a.repr)
