import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
import sys
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

import build_model
from aeroscapes_dataset import AeroscapesDataset, AEROSCAPES_RISK_SCORES
from mc_dropout import mc_dropout_inference
from temporal import compute_r_temp
from risk import compute_r_final
from zone_selection import select_landing_zone

torch.manual_seed(42)
torch.cuda.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

PATH = os.path.join(ROOT_DIR, "checkpoints/latest.pth")
ROOT = os.path.join(ROOT_DIR, "data/aeroscapes/aeroscapes")
FALSE_SAFE_SEQ = "200004"
FALSE_SAFE_ZONE = (341.0, 259.0)
N_WINDOWS = 10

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
mean = torch.tensor([0.485, 0.456, 0.406])
std  = torch.tensor([0.229, 0.224, 0.225])

dataset_val = AeroscapesDataset(ROOT, split='val', transform=transform, mask_transform=mask_transform)

with open(f'{ROOT}/ImageSets/val.txt') as f:
    stems = [l.strip() for l in f.readlines()]

from collections import defaultdict
seqs = defaultdict(list)
for i, s in enumerate(stems):
    seqs[s.split('_')[0]].append(i)

false_safe_indices = seqs[FALSE_SAFE_SEQ][:N_WINDOWS]

def returnR_sem_aero(prediction):
    risk_tensor = torch.tensor(
        [AEROSCAPES_RISK_SCORES[i] for i in range(len(AEROSCAPES_RISK_SCORES))]
    ).to(prediction.device)
    return torch.take(risk_tensor, prediction.long())

def denorm(t):
    t = t * std[:, None, None] + mean[:, None, None]
    return torch.clamp(t, 0, 1).permute(1, 2, 0).numpy()

print("Running inference on false safe sequence...")
predictions_list = []
r_unc_frame0 = None
frame0_image = None
frame0_gt = None

for i, idx in enumerate(false_safe_indices):
    print(f"Processing frame {i}, dataset idx {idx}")
    image, mask = dataset_val[idx]
    if i == 0:
        frame0_image = image
        frame0_gt = mask.numpy()
    batched = image.unsqueeze(0).to(device)
    prediction, r_unc = mc_dropout_inference(model, batched)
    print(f"r_unc type: {type(r_unc)}, shape: {r_unc.shape if r_unc is not None else 'None'}")
    predictions_list.append(prediction)
    if i == 0:
        r_unc_frame0 = r_unc.clone()
        print(f"Saved r_unc_frame0")

R_sem = returnR_sem_aero(predictions_list[0])
R_temp = compute_r_temp(predictions_list)

R_final_semtemp = compute_r_final(R_sem.squeeze().cpu(), r_unc_frame0.cpu(), R_temp.cpu(), w1=0.5, w2=0.0, w3=0.5).numpy()
R_final_full    = compute_r_final(R_sem.squeeze().cpu(), r_unc_frame0.cpu(), R_temp.cpu(), w1=0.5, w2=0.25, w3=0.25).numpy()

numpy_image = denorm(frame0_image)
R_sem_np    = R_sem.squeeze().cpu().numpy()
R_unc_np    = r_unc_frame0.cpu().numpy()
R_temp_np   = R_temp.cpu().numpy()

row, col = int(FALSE_SAFE_ZONE[0]), int(FALSE_SAFE_ZONE[1])
half = 20

fig, axes = plt.subplots(2, 4, figsize=(22, 11))
fig.suptitle("Why the system catches what sem+temp misses", fontsize=14, fontweight='bold', y=0.98)

axes[0,0].imshow(numpy_image, aspect='auto')
rect = patches.Rectangle((col-half, row-half), half*2, half*2, linewidth=2, edgecolor='red', facecolor='none')
axes[0,0].add_patch(rect)
axes[0,0].plot(col, row, marker='+', color='red', markersize=12, markeredgewidth=2)
axes[0,0].set_title("sem+temp selects this zone (red)", fontsize=10)
axes[0,0].axis('off')

axes[0,1].imshow(R_temp_np, cmap='RdYlGn_r', vmin=0, vmax=1, aspect='auto')
rect2 = patches.Rectangle((col-half, row-half), half*2, half*2, linewidth=2, edgecolor='white', facecolor='none')
axes[0,1].add_patch(rect2)
axes[0,1].set_title("R_temp -- stable region pulls risk down", fontsize=10)
axes[0,1].axis('off')
plt.colorbar(axes[0,1].images[0], ax=axes[0,1], fraction=0.046, pad=0.04)

gt_patch = frame0_gt[max(0,row-half):min(512,row+half), max(0,col-half):min(512,col+half)]
class_names = ['Background','Person','Bike','Car','Drone','Boat','Animal','Obstacle','Construction','Vegetation','Road','Sky']
unique_classes = np.unique(gt_patch)
gt_label = ', '.join([class_names[c] for c in unique_classes if c < len(class_names)])
axes[0,2].imshow(R_final_semtemp, cmap='RdYlGn_r', vmin=0, vmax=1, aspect='auto')
rect3 = patches.Rectangle((col-half, row-half), half*2, half*2, linewidth=2, edgecolor='red', facecolor='none')
axes[0,2].add_patch(rect3)
axes[0,2].set_title(f"R_final (sem+temp)\nPatch ground truth: {gt_label}", fontsize=9)
axes[0,2].axis('off')
plt.colorbar(axes[0,2].images[0], ax=axes[0,2], fraction=0.046, pad=0.04)

hist_vals = R_final_semtemp.flatten()
axes[0,3].hist(hist_vals, bins=50, color='steelblue', alpha=0.8)
axes[0,3].axvline(x=0.5, color='red', linewidth=2, linestyle='--', label='threshold=0.5')
axes[0,3].set_title("R_final pixel distribution (sem+temp)", fontsize=10)
axes[0,3].set_xlabel("Risk score")
axes[0,3].set_ylabel("Pixel count")
axes[0,3].legend()

axes[1,0].imshow(numpy_image, aspect='auto')
axes[1,0].set_title("Full system -- no zone selected (correct)", fontsize=10)
axes[1,0].axis('off')

axes[1,1].imshow(R_unc_np, cmap='RdYlGn_r', vmin=0, vmax=1, aspect='auto')
rect4 = patches.Rectangle((col-half, row-half), half*2, half*2, linewidth=2, edgecolor='white', facecolor='none')
axes[1,1].add_patch(rect4)
axes[1,1].set_title("R_unc -- high uncertainty in same region", fontsize=10)
axes[1,1].axis('off')
plt.colorbar(axes[1,1].images[0], ax=axes[1,1], fraction=0.046, pad=0.04)

axes[1,2].imshow(R_final_full, cmap='RdYlGn_r', vmin=0, vmax=1, aspect='auto')
axes[1,2].set_title("R_final (full system)\nUncertainty raises risk above threshold", fontsize=9)
axes[1,2].axis('off')
plt.colorbar(axes[1,2].images[0], ax=axes[1,2], fraction=0.046, pad=0.04)

hist_vals_full = R_final_full.flatten()
axes[1,3].hist(hist_vals_full, bins=50, color='steelblue', alpha=0.8)
axes[1,3].axvline(x=0.5, color='red', linewidth=2, linestyle='--', label='threshold=0.5')
axes[1,3].set_title("R_final pixel distribution (full system)", fontsize=10)
axes[1,3].set_xlabel("Risk score")
axes[1,3].set_ylabel("Pixel count")
axes[1,3].legend()

plt.tight_layout()
plt.savefig(os.path.join(ROOT_DIR, "outputs/visual_proof_fixed.png"), dpi=150, bbox_inches='tight')
plt.show()
print("Saved to outputs/visual_proof_fixed.png")
