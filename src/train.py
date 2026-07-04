import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.nn.functional as f
from transformers import SegformerForSemanticSegmentation
import torch.optim as optim
from dataset import UAVidDataset
import build_model

NUM_EPOCHS=3
PATH="/home/hanan/Land_Uncer10/root/checkpoints/latest.pth"
DROPOUT_PATH="/home/hanan/Land_Uncer10/root/checkpoints/latest_dropout.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Is Cuda available?:",torch.cuda.is_available())
model = build_model.build_model(checkpoint_path=PATH)

model.decode_head.classifier = nn.Conv2d(
    768,
    8,
    kernel_size=1
)

model = model.to(device)

for name,param in model.named_parameters():
    if name.startswith('segformer.'):
        param.requires_grad=False
    elif name.startswith('decode_head.'):
        param.requires_grad=True
trainable_params=[p for p in model.parameters() if p.requires_grad]
optimizer=optim.AdamW(trainable_params,lr=1e-4)
criterion=nn.CrossEntropyLoss()

transform = transforms.Compose([
    transforms.Resize((512, 512)), # Resize to fit GPU memory
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

mask_transform = transforms.Compose([
    transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.NEAREST)
])


dataset_train = UAVidDataset(root_dir='/home/hanan/Land_Uncer10/root/data/archive',
                              split='train', 
                             transform=transform, mask_transform=mask_transform)
dataset_val = UAVidDataset(root_dir='/home/hanan/Land_Uncer10/root/data/archive',
                           split="val",transform=transform,
                           mask_transform=mask_transform)

# Create DataLoader
dataloader_train = DataLoader(dataset_train, batch_size=4, shuffle=True, 
                              num_workers=2, pin_memory=True)
dataloader_val = DataLoader(dataset_val, batch_size=4, shuffle= True,
                             num_workers=2, pin_memory=True)


#images, masks = next(iter(dataloader_train))
for epoch in range(NUM_EPOCHS):
    print("Epoch",epoch+1,"/",NUM_EPOCHS)
    running_loss=0
    model.train()
    for images,masks in dataloader_train:
        images=images.to(device)
        masks=masks.to(device)
        outputs=model(pixel_values=images)
        logits=outputs.logits
        logits=f.interpolate(input=logits,size=masks.shape[-2:],mode='bilinear',
                            align_corners=False)
        loss=criterion(logits,masks)
        running_loss+=loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("Training Loss:",running_loss/len(dataloader_train))
    with torch.no_grad():
        model.eval()
        running_loss=0
        for images,masks in dataloader_val:
            images=images.to(device)
            masks=masks.to(device)
            outputs=model(pixel_values=images)
            logits=outputs.logits
            logits=f.interpolate(input=logits,size=masks.shape[-2:],mode='bilinear',
                                align_corners=False)
            loss=criterion(logits,masks)
            running_loss+=loss.item()
            optimizer.step()
        print("Val Loss:",running_loss/len(dataloader_val))
    torch.save(model.state_dict(),DROPOUT_PATH)