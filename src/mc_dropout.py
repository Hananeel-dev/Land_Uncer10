import torch
import torch.nn as nn
import torch.nn.functional as f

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
    all_probs = torch.stack(all_probs, dim=0).squeeze(1)
    mean_probs = all_probs.mean(dim=0)
    prediction = mean_probs.argmax(dim=0)
    epsilon = 1e-10
    entropy = -(mean_probs * torch.log(mean_probs + epsilon)).sum(dim=0)
    r_unc = entropy / torch.log(torch.tensor(8.0))
    return prediction, r_unc
