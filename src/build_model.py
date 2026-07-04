import torch
import torch.nn as nn
from transformers import SegformerForSemanticSegmentation

def build_model(checkpoint_path=None):
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512"
    )
    model.decode_head.classifier = nn.Sequential(
        nn.Dropout(p=0.15),
        nn.Conv2d(768, 8, kernel_size=1)
    )
    if checkpoint_path:
        model.load_state_dict(torch.load(checkpoint_path), strict=False)
    #print(model.decode_head.classifier)
    return model
#build_model()