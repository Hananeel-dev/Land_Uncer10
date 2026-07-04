import torch
import risk
N_WINDOWS= 10
N_CLASSES=len(risk.SEMANTIC_RISK_SCORES.keys())
epsilon=1e-10

def compute_r_temp(n_predictions):
    prediction_stack=torch.stack(n_predictions)
    result_stack=[]
    for i in range(N_CLASSES):
        result=torch.eq(prediction_stack,i)
        result_percent=result.sum(dim=0)
        result_stack.append(result_percent)
    result_stack=torch.stack(result_stack,dim=0)
    result_stack_per_window=(result_stack/N_WINDOWS).float()
    entropy= -(result_stack_per_window * torch.log(result_stack_per_window + epsilon)).sum(dim=0)
    r_temp=entropy/torch.log(torch.tensor(8.0))

    return r_temp
