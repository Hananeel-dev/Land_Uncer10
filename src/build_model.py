import torch
import torch.nn as nn
from transformers import SegformerForSemanticSegmentation


def build_model(checkpoint_path=None):
    """SegFormer-B2 with an 8-class UAVid head.

    The head is a plain Conv2d because that is what checkpoints/latest.pth was
    trained and saved with (keys decode_head.classifier.weight / .bias).
    MC Dropout uses the decoder's own dropout layer (decode_head.dropout, p=0.1).

    The checkpoint is loaded with strict=True so a head/checkpoint mismatch
    raises an error instead of silently leaving a randomly initialised head.
    """
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512"
    )
    model.decode_head.classifier = nn.Conv2d(768, 8, kernel_size=1)
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    return model
