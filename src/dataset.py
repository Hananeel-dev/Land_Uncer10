import os 
import torch
from torch.utils.data import Dataset
from PIL import Image 
import numpy as np

Color_To_Class={(0,0,0):0,
                (128,0,0):1,
                (128,64,128):2,
                (0,128,0):3,
                (128,128,0):4,
                (64,0,128):5,
                (192,0,192):6,
                (64,64,0):7}

class UAVidDataset(Dataset):
    def __init__(self,root_dir,split='train',transform=None,mask_transform=None):
        self.root_dir=root_dir
        self.split=split
        self.transform= transform
        self.mask_transform=mask_transform
        self.images=[]
        self.masks=[]

        split_dir=os.path.join(root_dir,split)
        sequences=sorted(os.listdir(split_dir))

        for seq in sequences:
            img_dir=os.path.join(split_dir,seq,"Images")
            lbl_dir=os.path.join(split_dir,seq,"Labels")

            if os.path.exists(img_dir) and os.path.exists(lbl_dir):
                img_files = sorted(os.listdir(img_dir))
                for img_file in img_files:
                    self.images.append(os.path.join(img_dir, img_file))
                    self.masks.append(os.path.join(lbl_dir, img_file))
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Open image and mask
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path)
        

        if self.transform:  
            image = self.transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)
        mask_rgb=np.array(mask)
        label_map=np.zeros(mask_rgb.shape[:2],dtype=np.uint8)
        for color,class_id in Color_To_Class.items():
            matching_pixels = np.all(mask_rgb == color, axis=-1)
            label_map[matching_pixels] = class_id
        #print(np.unique(label_map))
        mask_tensor = torch.as_tensor(label_map, dtype=torch.long)
        
        return image, mask_tensor  


# Create Dataset instances


# Iterate through the loader
# for images, masks in dataloader_train:
#     print(f"Image batch shape: {images.shape}")
#     print(f"Mask batch shape: {masks.shape}")
#     print(f"Image Dtype:{images.dtype}")
#     print(f"Label Dtype:{masks.dtype}")
#     print(f"Image max:{images.max()}")
#     print(f"Images min:{images.min()}")
#     print(f"Unique Labels:{torch.unique(masks)}")
#     break