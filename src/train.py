import torch, torch.nn as nn, torch.optim as optim
from tqdm import tqdm
from .utils import set_seed, cifar10_loaders
from .models import EarlyExitCNN
import math

def train(num_epochs=10, lr=1e-3, joint=False, alpha=0.3, device=None,heavy_tail=False, tail_repeats=2, tail_channels=128):
    
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0,1], got {alpha}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    set_seed(42)
    train_dl, test_dl = cifar10_loaders()
    model = EarlyExitCNN(n_classes=10, heavy_tail=heavy_tail,
                        tail_repeats=tail_repeats, tail_channels=tail_channels).to(device)
    # loss (replace ce = nn.CrossEntropyLoss() )
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    # optimizer (add weight decay)
    opt = optim.Adam(model.parameters(), lr=lr,weight_decay=5e-4)
    # cosine schedule
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)

    print(f"[train] joint={joint}  alpha={alpha}")      
    
    for epoch in range(num_epochs):
        model.train()
        for x,y in tqdm(train_dl, desc=f"Epoch {epoch+1}/{num_epochs}"):
            x,y = x.to(device), y.to(device)
            if joint:
                logit1, logit2 = model(x, return_all=True)
                loss = alpha*ce(logit1,y) + (1.0-alpha)*ce(logit2,y)
            else:
                logit2 = model(x)
                loss = ce(logit2,y)
            opt.zero_grad(); loss.backward(); opt.step();scheduler.step()

    # quick eval
    model.eval(); correct2=0; total=0; correct1=0
    with torch.no_grad():
        for x,y in test_dl:
            x,y = x.to(device), y.to(device)
            l1,l2 = model(x, return_all=True)
            pred2 = l2.argmax(1); correct2 += (pred2==y).sum().item()
            pred1 = l1.argmax(1); correct1 += (pred1==y).sum().item()
            total += y.size(0)
    print("EarlyExit Accuracy:", (correct1/total)*100, "Final Accuracy:", (correct2/total)*100)
    torch.save({
        "state_dict": model.state_dict(),
        "model_kwargs": {
            "n_classes": 10,
            "heavy_tail": heavy_tail,
            "tail_repeats": tail_repeats,
            "tail_channels": tail_channels,
        },
        "alpha": alpha, "joint": joint, "epochs": num_epochs, "lr": lr
    }, "earlyexit.pt")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy_tail", action="store_true")
    ap.add_argument("--tail_repeats", type=int, default=2)
    ap.add_argument("--tail_channels", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--joint", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.3)
    args = ap.parse_args()
    train(num_epochs=args.epochs, lr=args.lr, joint=args.joint,alpha=args.alpha,heavy_tail=args.heavy_tail, tail_repeats=args.tail_repeats, tail_channels=args.tail_channels)
