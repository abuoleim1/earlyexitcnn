import torch, random, numpy as np
from torchvision import datasets, transforms

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def cifar10_loaders(bs=128, root="data"):
    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.25) 
    ])
    tf_test = transforms.ToTensor()
    train = datasets.CIFAR10(root, train=True, download=True, transform=tf_train)
    test  = datasets.CIFAR10(root, train=False, download=True, transform=tf_test)
    return (torch.utils.data.DataLoader(train, batch_size=bs, shuffle=True, num_workers=2),
            torch.utils.data.DataLoader(test,  batch_size=bs, shuffle=False, num_workers=2))
