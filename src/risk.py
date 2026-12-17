import torch
#0 (Background clutter) = 0.85
#1 (Building)           = 0.85
#2 (Road)               = 0.75
#3 (Tree)               = 0.95
#4 (Low vegetation)     = 0.20
#5 (Moving car)         = 0.90
#6 (Static car)         = 0.70
#7 (Human)              = 1.00
SEMANTIC_RISK_SCORES={0:0.85,
                      1:0.85,
                      2:0.75,
                      3:0.95,
                      4:0.2,
                      5:0.9,
                      6:0.7,
                      7:1}

def returnR_sem(predictions):
    risk_tensor=torch.tensor([SEMANTIC_RISK_SCORES[i] 
                              for i in range(len(SEMANTIC_RISK_SCORES))]).to(predictions.device)
    mapped_tensor=torch.take(risk_tensor,predictions.long())
    return mapped_tensor

def compute_r_final(r_sem, r_unc, r_temp, w1=0.5, w2=0.25, w3=0.25):
    r_final = w1 * r_sem + w2 * r_unc + w3 * r_temp
    return torch.clamp(r_final, 0, 1)