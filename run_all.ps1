# Full pipeline: data -> train all models -> zero-day tests -> binary-image ablation
python prepare_data.py
foreach ($m in "cz_resswin", "cz_resvit", "swin", "resnet", "cnn") {
    python train.py --model $m
    python zero_shot_eval.py --model $m
}
python prepare_data.py --only iot23 --repr binary
python train.py --model cz_resswin --repr binary
