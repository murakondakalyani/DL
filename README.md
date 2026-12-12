# CZ-ResSwin: zero-day IoT attack detection with a ResNet and Swin Transformer

This re-implements Nitrat et al. (IEEE OJ-COMS 2025, CZ-ResViT), with the ViT swapped for a Swin Transformer.

## Pipeline (paper Fig. 1 / 2 / 9)
1. **`prepare_data.py`**:
   - Drops columns that are mostly null, label-encodes the rest, then picks the top 15 features by RF-SHAP.
   - Applies min-max scaling to [-1, 1].
   - Takes a sliding window of 15 rows and computes the 15×15 Pearson correlation matrix.
   - Renders each matrix as a 224×224 contour heatmap (coolwarm).
   - Image counts: IoT-23 has 1688 per class (5 classes). CIC IoT 2023 and IoTID20 have 480 benign and 480 malicious each.
2. **`train.py`**: trains the base model on IoT-23 only, using an 80:20 split. It saves `best.pt` and the class prototypes.
3. **`zero_shot_eval.py`**: applies the IoT-23 model unchanged to CIC IoT 2023 and IoTID20. It reports binary Benign/Malicious accuracy, P, R and F1, using two methods: grouped softmax output and prototype cosine matching.

## Models (`czswin/models.py`)
| name | description |
|---|---|
| `cz_resswin` | **Proposed.** ResNet-50 up to layer3 gives a 14×14×1024 map, followed by a 1×1 projection. Next come Swin stage 1 (14×14, windows of 7, shifted), patch merging, and Swin stage 2 (7×7). Pooling and an MLP head finish the model. |
| `cz_resvit` | The paper's model: ResNet-50 7×7×2048 map → 49 tokens + CLS → Transformer encoder |
| `swin` | Swin-T baseline (timm, ImageNet-pretrained), used instead of the paper's ViT baseline |
| `vit`, `resnet`, `cnn` | Paper baselines |

Why the hybrid branches after layer3: on the paper's 7×7 map, one 7×7 window covers the whole map. At that size Swin attention is the same as ViT attention. A 14×14 grid gives the shifted windows something to do.

## Setup
```powershell
python -m pip install -r requirements.txt   # CUDA build: see pytorch.org for the right index-url
gdown --folder "https://drive.google.com/drive/folders/1ktZMZXqY71vnUlaEWcVIHliU-y7FVGdN" -O data/raw
```
Then point `DATASETS` in `czswin/config.py` at the folders or files under `data/raw`. Label columns are detected by name (`label`, `detailed-label`, `Label`, `Cat`, `Sub_Cat`, ...). IoT-23 classes are assigned by matching keywords (`IOT23_KEYWORDS`).

## Run
```powershell
./run_all.ps1          # or step by step:
python prepare_data.py
python train.py --model cz_resswin
python zero_shot_eval.py --model cz_resswin
python train.py --model cz_resswin --cv 5               # Table 12
python prepare_data.py --only iot23 --repr binary; python train.py --model cz_resswin --repr binary  # Table 10
```
Results go to `runs/<model>_<repr>/`: metrics JSON, confusion-matrix PNGs, and history.

## Notes / deviations
- The paper keeps `ts`, `uid` and the IP addresses as IoT-23 features. These are identifiers and can leak the label. Set `DROP_IDENTIFIERS=True` in the config to remove them.
- The paper does not give the window stride. The default here is 15 (no overlap). If a class has too few rows, the code switches to overlapping windows.
- With a 4 GB GPU, keep `--bs 32` with AMP. If you run out of memory, lower it to 16.


gdown --folder "<https://drive.google.com/drive/folders/1ktZMZXqY71vnUlaEWcVIHliU-y7FVGdN?usp=drive_link>" -O data/raw

gdown --folder "https://drive.google.com/drive/folders/1ktZMZXqY71vnUlaEWcVIHliU-y7FVGdN" -O data/raw

powershell -ExecutionPolicy Bypass -File run_training.ps1


cd D:\Labs\DeepLearning\Project

.\.venv\Scripts\python.exe -c "import torch; from czswin.models import build_model; x=torch.randn(2,3,224,224); [print(n, tuple(build_model(n,5,False)(x).shape), f'{sum(p.numel() for p in build_model(n,5,False).parameters())/1e6:.2f}M') for n in ['cnn','resnet','swin','cz_resvit','cz_resswin']]"

cd D:\Labs\DeepLearning\Project
.\.venv\Scripts\python.exe demo.py


.\.venv\Scripts\Activate.ps1
python train.py --model cz_resswin
.\.venv\Scripts\python.exe demo.py


cd D:\Labs\DeepLearning\Project
powershell -ExecutionPolicy Bypass -File run_training.ps1
