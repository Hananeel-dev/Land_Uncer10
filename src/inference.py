import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torch.nn.functional as f
from transformers import SegformerForSemanticSegmentation
from dataset import UAVidDataset
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import risk
import temporal
import zone_selection
N_WINDOWS=10

PATH=os.path.join(ROOT_DIR, "checkpoints/latest.pth")
mean = torch.tensor([0.485, 0.456, 0.406])
std = torch.tensor([0.229, 0.224, 0.225])


def mc_dropout_inference(model, image_tensor, n_passes=20):
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
    
    all_probs = []
    with torch.no_grad():
        for _ in range(n_passes):
            output = model(pixel_values=image_tensor)
            logits = output.logits
            logits = f.interpolate(logits, size=(512, 512), 
                                   mode='bilinear', align_corners=False)
            probs = f.softmax(logits, dim=1)
            all_probs.append(probs)
        #print(all_probs)
    
    all_probs = torch.stack(all_probs, dim=0).squeeze(1)
 
    mean_probs = all_probs.mean(dim=0)
    
    prediction = mean_probs.argmax(dim=0)
    epsilon = 1e-10
    entropy = -(mean_probs * torch.log(mean_probs + epsilon)).sum(dim=0)
    r_unc = entropy / torch.log(torch.tensor(8.0))
    
    return prediction, r_unc


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Is Cuda available?:",torch.cuda.is_available())

model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b2-finetuned-ade-512-512"
)
model.decode_head.classifier = nn.Conv2d(
    768,
    8,
    kernel_size=1
)
model.load_state_dict(torch.load(PATH))
model=  model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((512, 512)), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

inv_normalize=transforms.Normalize(
    mean=[-m/s for m, s in zip(mean, std)],
    std=[1/s for s in std]
)

mask_transform = transforms.Compose([
    transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.NEAREST)
])


dataset_val = UAVidDataset(root_dir=os.path.join(ROOT_DIR, "data/archive"),
                           split="val_fixed",transform=transform,
                           mask_transform=mask_transform)

image_list = []
predictions_mc_list = []
ground_mask = None
frame0_image = None
R_unc_display = None

for i in range(N_WINDOWS):
    image, mask = dataset_val[i]
    if i == 0:
        ground_mask = mask.to(device)
        frame0_image = image
    batched_image = image.unsqueeze(0).to(device)
    prediction, r_unc = mc_dropout_inference(model, batched_image)
    predictions_mc_list.append(prediction)
    if i == 0:
        R_unc_display = r_unc
        R_sem = risk.returnR_sem(prediction)

R_temp = temporal.compute_r_temp(predictions_mc_list)
R_final= risk.compute_r_final(R_sem,r_unc,R_temp)

final_prediction_np = predictions_mc_list[0].cpu().numpy()
ground_mask_np = ground_mask.cpu().numpy()
R_sem_np = R_sem.squeeze().cpu().numpy()
R_unc_np = R_unc_display.cpu().numpy()
R_temp_np = R_temp.cpu().numpy() 
R_final_np = R_final.cpu().numpy()

landing_zone = zone_selection.select_landing_zone(R_final_np)

denormalized_tensor = frame0_image * std[:, None, None] + mean[:, None, None]
clipped_tensor = torch.clamp(denormalized_tensor, 0, 1)
numpy_image = clipped_tensor.permute(1, 2, 0).numpy()

colors = [(0, 'green'), (1, '#8B0000')]
risk_cmap = LinearSegmentedColormap.from_list('RiskMap', colors)

fig, axes = plt.subplots(1, 7, figsize=(38, 5))

axes[0].imshow(numpy_image, aspect='auto')
if landing_zone is not None:
    circle = plt.Circle((landing_zone[1], landing_zone[0]), 
                         radius=20, color='lime', fill=False, linewidth=2)
    axes[0].add_patch(circle)
    axes[0].plot(landing_zone[1], landing_zone[0], 
                 marker='+', color='lime', markersize=10, markeredgewidth=2)
axes[0].set_title("Original Image")
axes[0].axis('off')

axes[1].imshow(ground_mask_np, cmap="jet", vmin=0, vmax=7, aspect='auto')
axes[1].set_title("Ground Truth")
axes[1].axis("off")

axes[2].imshow(final_prediction_np, cmap="jet", vmin=0, vmax=7, aspect='auto')
axes[2].set_title("Predicted Segmentation")
axes[2].axis("off")

heatmap = axes[3].imshow(R_sem_np, cmap=risk_cmap, vmin=0, vmax=1, aspect='auto')
plt.colorbar(heatmap, ax=axes[3], fraction=0.046, pad=0.04)
axes[3].set_title('R_sem')
axes[3].axis('off')

im4 = axes[4].imshow(R_unc_np, cmap="RdYlGn_r", vmin=0, vmax=1, aspect='auto')
axes[4].set_title("R_unc")
axes[4].axis("off")
plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)

im5 = axes[5].imshow(R_temp_np, cmap="RdYlGn_r", vmin=0, vmax=1, aspect='auto')
axes[5].set_title("R_temp")
axes[5].axis("off")
plt.colorbar(im5, ax=axes[5], fraction=0.046, pad=0.04)

im6 = axes[6].imshow(R_final_np, cmap="RdYlGn_r", vmin=0, vmax=1, aspect='auto')
axes[6].set_title("R_final")
axes[6].axis("off")
plt.colorbar(im6, ax=axes[6], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.subplots_adjust(wspace=0.4)
plt.savefig(os.path.join(ROOT_DIR, "outputs/seven_panel_fixed.png"), dpi=150, bbox_inches='tight')
plt.show()





