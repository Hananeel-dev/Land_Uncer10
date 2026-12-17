import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import build_model
import risk
import pandas as pd
import numpy as np
from mc_dropout import mc_dropout_inference
from temporal import compute_r_temp
from risk import compute_r_final, returnR_sem
from zone_selection import select_landing_zone
from dataset import UAVidDataset

torch.manual_seed(42)
torch.cuda.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

CONDITIONS = [
    {"name": "sem_only",   "w1": 1.0,  "w2": 0.0,  "w3": 0.0},
    {"name": "sem_unc",    "w1": 0.5,  "w2": 0.5,  "w3": 0.0},
    {"name": "sem_temp",   "w1": 0.5,  "w2": 0.0,  "w3": 0.5},
    {"name": "full",       "w1": 0.5,  "w2": 0.25, "w3": 0.25},
]

CLIP_STARTS = [0, 10, 20, 30, 40, 50, 60]
N_WINDOWS = 10
PATH = os.path.join(ROOT_DIR, "checkpoints/latest.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_model.build_model(checkpoint_path=PATH)
model = model.to(device)

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
mask_transform = transforms.Compose([
    transforms.Resize((512, 512),
                      interpolation=transforms.InterpolationMode.NEAREST)
])

dataset_val = UAVidDataset(
    root_dir=os.path.join(ROOT_DIR, "data/archive"),
    split="val_fixed",
    transform=transform,
    mask_transform=mask_transform
)

def evaluate_safe_zone(selected_zone, ground_truth_np, risk_map_shape,
                       patch_size=40, max_risky_fraction=0.2):
    """
    Returns: 'abstain', 'safe', or 'false_safe'
    """
    if selected_zone is None:
        return "abstain"         

    gt_h, gt_w = ground_truth_np.shape[:2]
    row = int(selected_zone[0] * gt_h / risk_map_shape[0])
    col = int(selected_zone[1] * gt_w / risk_map_shape[1])
    half = patch_size // 2
    row_start, row_end = max(0, row - half), min(gt_h, row + half)  # <-- no hardcoded 512
    col_start, col_end = max(0, col - half), min(gt_w, col + half)
    patch = ground_truth_np[row_start:row_end, col_start:col_end]

    unmatched = set(np.unique(patch).tolist()) - set(risk.SEMANTIC_RISK_SCORES.keys())
    if unmatched:
        print(f"[WARN] GT classes not in SEMANTIC_RISK_SCORES, treating as risk=1.0: {unmatched}")
    max_class = int(ground_truth_np.max())
    lut = np.ones(max_class + 1, dtype=np.float32)          # default = 1.0, conservative
    for cls, score in risk.SEMANTIC_RISK_SCORES.items():
        if isinstance(cls, (int, np.integer)) and cls <= max_class:
            lut[cls] = score
    pixels_sem_risk = lut[patch]

    fraction_risky = (pixels_sem_risk > 0.5).mean()
    return "safe" if fraction_risky <= max_risky_fraction else "false_safe"

ablation_results = []

for condition in CONDITIONS:
    print(f"Running: {condition['name']}")
    clip_outcomes = []

    for clip_start in CLIP_STARTS:
        print(f"  clip {clip_start}")
        predictions_list = []
        r_unc_frame0 = None
        ground_truth_np = None

        for i in range(N_WINDOWS):
            image, mask = dataset_val[clip_start + i]
            if i == 0:
                ground_truth_np = mask.numpy()
            batched_image = image.unsqueeze(0).to(device)
            prediction, r_unc = mc_dropout_inference(model, batched_image)
            predictions_list.append(prediction)
            if i == 0:
                r_unc_frame0 = r_unc

        R_sem = returnR_sem(predictions_list[0])
        R_sem_np = R_sem.squeeze().cpu().numpy()
        R_unc_np = r_unc_frame0.cpu().numpy()
        R_temp = compute_r_temp(predictions_list)
        R_temp_np = R_temp.cpu().numpy()

        R_final_np = compute_r_final(
            R_sem.squeeze().cpu(),
            r_unc_frame0.cpu(),
            R_temp.cpu(),
            w1=condition["w1"],
            w2=condition["w2"],
            w3=condition["w3"]
        ).numpy()

        landing_zone = select_landing_zone(R_final_np,threshold=0.5)
        result = evaluate_safe_zone(landing_zone, ground_truth_np, risk_map_shape=R_final_np.shape)
        clip_outcomes.append(result)
        print(f"    zone: {landing_zone}  safe: {result}")

    false_safe_rate = clip_outcomes.count("false_safe") / len(CLIP_STARTS)
    false_safe_count = clip_outcomes.count("false_safe")
    safe_count = clip_outcomes.count("safe")
    abstain_count = clip_outcomes.count("abstain")
    selection_rate = (false_safe_count + safe_count) / len(CLIP_STARTS)
    ablation_results.append({
    "condition": condition["name"],
    "false_safe_rate": round(false_safe_rate, 3),
    "false_safe_count": false_safe_count,
    "safe_count": safe_count,
    "abstain_count": abstain_count,
    "selection_rate": round(selection_rate, 3),
    "total_clips": len(CLIP_STARTS)
})
    print(f"  false safe rate: {false_safe_rate:.3f}")
df = pd.DataFrame(ablation_results)
print("\n=== Ablation Results ===")
print(df.to_string(index=False))
df.to_csv(os.path.join(ROOT_DIR, "outputs/ablation_results_fixed.csv"), index=False)
print("\nSaved to outputs/ablation_results_fixed.csv")
