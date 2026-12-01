import torch
def add_clock(state, elapsed):
    # Independent simulator clock; no demo actions, bottle position, or phase labels.
    frac=torch.as_tensor(elapsed,device=state.device,dtype=state.dtype).reshape(-1,1)/18.
    features=torch.cat([frac*2-1,torch.sin(torch.pi*frac),torch.cos(torch.pi*frac)],dim=-1)
    return torch.cat([state,features],dim=-1)
