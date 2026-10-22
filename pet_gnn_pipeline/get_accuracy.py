import torch
c = torch.load("data/best_model.pt", weights_only=False)
print("best epoch:", c["epoch"])
print("validation pairwise accuracy:", c["val_pairwise_acc"])