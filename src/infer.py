import torch, time
from torchvision import datasets, transforms
from torch.nn.functional import softmax
from .models import EarlyExitCNN

def get_device():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")

def evaluate(threshold=0.9, device=None,quiet=False,measure="model"):
    device=device or get_device()
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # load model (works with either raw state_dict or dict checkpoint)
    ckpt = torch.load("earlyexit.pt", map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        mkw = ckpt.get("model_kwargs", {"n_classes": 10})
        state = ckpt["state_dict"]
    else:
        mkw = {"n_classes": 10}
        state = ckpt
    model = EarlyExitCNN(**mkw).to(device)
    model.load_state_dict(state)
    model.eval()

    

    if not quiet:
        print("Loaded model_kwargs:", mkw)
        print("Device:", device)

    test = datasets.CIFAR10("data", train=False, download=True, transform=transforms.ToTensor())
    loader = torch.utils.data.DataLoader(test, batch_size=128, shuffle=False,num_workers=2)

    n, correct, used_exit1 = 0, 0, 0
    t_total0 = time.perf_counter()
    t_model=0.0
    model.eval()
    with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)

                # -------- Stage 1: compute to early head for everyone
                t1 = time.perf_counter()
                x1 = model.b1(x)
                x2 = model.b2(x1)
                l1 = model.exit1(x2)
                p1 = softmax(l1, dim=1)
                conf1, pred1 = p1.max(dim=1)
                mask_e = conf1 >= threshold     # which samples exit early?
                used_exit1 += mask_e.sum().item()

                # start with early predictions; we'll overwrite the hard ones
                pred_final = pred1.clone()

                # -------- Stage 2: run deep path ONLY for hard examples
                if (~mask_e).any():
                    x2_hard = x2[~mask_e]
                    x3 = model.b3(x2_hard)
                    if hasattr(model, "tail"):
                        x3 = model.tail(x3)
                    l2_hard = model.exit2(x3)
                    pred2_hard = l2_hard.argmax(1)
                    pred_final[~mask_e] = pred2_hard

                # sync for accurate timing
                if device.type == "cuda": torch.cuda.synchronize()
                elif device.type == "mps": torch.mps.synchronize()
                t_model += time.perf_counter() - t1

                correct += (pred_final == y).sum().item()
                n += y.size(0)

    t_total = time.perf_counter() - t_total0
    acc = correct / n
    early_pct = 100.0 * used_exit1 / n
    wall = t_model if measure == "model" else t_total
    if not quiet:
        # keep the output simple so sweep scripts parse it reliably
        print(f"Accuracy: {acc:.4f}, Early exits % of images classified at early head, higher % faster, lower energy: {early_pct:.2f}%, Wall time: {wall:.2f}s")
    return acc, early_pct, wall
        
    

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--measure", type=str, default="model", choices=["model","total"])
    args = ap.parse_args()
    evaluate(threshold=args.threshold,measure=args.measure)
