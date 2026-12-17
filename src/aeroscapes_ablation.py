import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import build_model
import pandas as pd
import numpy as np
from collections import defaultdict
from mc_dropout import mc_dropout_inference
from temporal import compute_r_temp
from risk import compute_r_final
from aeroscapes_dataset import AeroscapesDataset, AEROSCAPES_RISK_SCORES
from zone_selection import select_landing_zone

torch.manual_seed(42)
torch.cuda.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

CONDITIONS = [
    {"name": "sem_only",  "w1": 1.0,  "w2": 0.0,  "w3": 0.0},
    {"name": "sem_unc",   "w1": 0.5,  "w2": 0.5,  "w3": 0.0},
    {"name": "sem_temp",  "w1": 0.5,  "w2": 0.0,  "w3": 0.5},
    {"name": "full",      "w1": 0.5,  "w2": 0.25, "w3": 0.25},
]

N_WINDOWS = 10
PATH = os.path.join(ROOT_DIR, "checkpoints/latest.pth")
ROOT = os.path.join(ROOT_DIR, "data/aeroscapes/aeroscapes")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_model.build_model(checkpoint_path=PATH)
model = model.to(device)

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
mask_transform = transforms.Compose([
    transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.NEAREST)
])

dataset_val = AeroscapesDataset(
    root_dir=ROOT,
    split='val',
    transform=transform,
    mask_transform=mask_transform
)

with open(f'{ROOT}/ImageSets/val.txt') as f:
    stems = [l.strip() for l in f.readlines()]

seqs = defaultdict(list)
for i, s in enumerate(stems):
    seq_id = s.split('_')[0]
    seqs[seq_id].append(i)

valid_seqs = {seq_id: indices for seq_id, indices in seqs.items() if len(indices) >= N_WINDOWS}
clip_starts = [(seq_id, indices[:N_WINDOWS]) for seq_id, indices in valid_seqs.items()]

print(f"Running ablation across {len(clip_starts)} sequences")

def returnR_sem_aero(prediction):
    risk_tensor = torch.tensor(
        [AEROSCAPES_RISK_SCORES[i] for i in range(len(AEROSCAPES_RISK_SCORES))]
    ).to(prediction.device)
    return torch.take(risk_tensor, prediction.long())

def evaluate_safe_zone(selected_zone, ground_truth_np, risk_map_shape, patch_size=40, max_risky_fraction=0.2):
    if selected_zone is None:
        return "abstain"
    gt_h, gt_w = ground_truth_np.shape[:2]
    row = int(selected_zone[0] * gt_h / risk_map_shape[0])
    col = int(selected_zone[1] * gt_w / risk_map_shape[1])
    half = patch_size // 2
    row_start, row_end = max(0, row - half), min(gt_h, row + half)
    col_start, col_end = max(0, col - half), min(gt_w, col + half)
    patch = ground_truth_np[row_start:row_end, col_start:col_end]
    max_class = int(ground_truth_np.max())
    lut = np.ones(max_class + 1, dtype=np.float32)
    for cls, score in AEROSCAPES_RISK_SCORES.items():
        if cls <= max_class:
            lut[cls] = score
    pixels_sem_risk = lut[patch]
    fraction_risky = (pixels_sem_risk > 0.5).mean()
    return "safe" if fraction_risky <= max_risky_fraction else "false_safe"

ablation_results = []

for condition in CONDITIONS:
    print(f"Running: {condition['name']}")
    clip_outcomes = []

    for seq_id, indices in clip_starts:
        print(f"  seq {seq_id}")
        predictions_list = []
        r_unc_frame0 = None
        ground_truth_np = None

        for i, dataset_idx in enumerate(indices):
            image, mask = dataset_val[dataset_idx]
            if i == 0:
                ground_truth_np = mask.numpy()
            batched_image = image.unsqueeze(0).to(device)
            prediction, r_unc = mc_dropout_inference(model, batched_image)
            predictions_list.append(prediction)
            if i == 0:
                r_unc_frame0 = r_unc

        R_sem = returnR_sem_aero(predictions_list[0])
        R_temp = compute_r_temp(predictions_list)

        R_final_np = compute_r_final(
            R_sem.squeeze().cpu(),
            r_unc_frame0.cpu(),
            R_temp.cpu(),
            w1=condition["w1"],
            w2=condition["w2"],
            w3=condition["w3"]
        ).numpy()

        landing_zone = select_landing_zone(R_final_np, threshold=0.5)
        result = evaluate_safe_zone(landing_zone, ground_truth_np, risk_map_shape=R_final_np.shape)
        clip_outcomes.append(result)
        print(f"    zone: {landing_zone}  result: {result}")

    false_safe_count = clip_outcomes.count("false_safe")
    safe_count = clip_outcomes.count("safe")
    abstain_count = clip_outcomes.count("abstain")
    false_safe_rate = false_safe_count / len(clip_starts)
    selection_rate = (false_safe_count + safe_count) / len(clip_starts)

    ablation_results.append({
        "condition": condition["name"],
        "false_safe_rate": round(false_safe_rate, 3),
        "false_safe_count": false_safe_count,
        "safe_count": safe_count,
        "abstain_count": abstain_count,
        "selection_rate": round(selection_rate, 3),
        "total_clips": len(clip_starts)
    })
    print(f"  false_safe_rate: {false_safe_rate:.3f}  abstains: {abstain_count}  safe: {safe_count}")

df = pd.DataFrame(ablation_results)
print("\n=== Aeroscapes Ablation Results ===")
print(df.to_string(index=False))
df.to_csv(os.path.join(ROOT_DIR, "outputs/aeroscapes_ablation_results_fixed.csv"), index=False)
print("\nSaved to outputs/aeroscapes_ablation_results_fixed.csv")