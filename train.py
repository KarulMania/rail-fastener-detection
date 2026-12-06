"""Fine-tune Xception on data/train, keep the best epoch on data/val, save it with a decision threshold.

Usage: python train.py
"""
import numpy as np
import timm
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

EPOCHS = 15
BATCH = 16
LR = 1e-4
TARGET_RECALL = 0.95  # flagging for human review: missing a defect costs more than a false alarm

torch.manual_seed(0)
device = "cuda"

model = timm.create_model("legacy_xception", pretrained=True, num_classes=1).to(device)
cfg = model.pretrained_cfg  # the input size and normalization the pretrained weights expect
size = cfg["input_size"][1]
normalize = transforms.Normalize(cfg["mean"], cfg["std"])

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(size, scale=(0.3, 1.0)),  # tight crops also mimic close-up shots
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
    transforms.ToTensor(),
    normalize,
])
eval_tf = transforms.Compose([transforms.Resize(size), transforms.ToTensor(), normalize])

train_ds = datasets.ImageFolder("data/train", train_tf)
val_ds = datasets.ImageFolder("data/val", eval_tf)
assert train_ds.classes == val_ds.classes == ["defective", "non_defective"]
train_dl = DataLoader(train_ds, BATCH, shuffle=True)
val_dl = DataLoader(val_ds, 64)


def is_defective(labels):
    return (labels == 0).float()  # ImageFolder sorts class folders, so defective = 0; the model predicts defective = 1


@torch.no_grad()
def predict(loader):
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        with torch.autocast(device):
            probs.append(model(x.to(device)).float().sigmoid().squeeze(1).cpu())
        targets.append(is_defective(y))
    return torch.cat(probs).numpy(), torch.cat(targets).numpy()


loss_fn = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
scaler = torch.amp.GradScaler()

best_ap = 0
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    for x, y in train_dl:
        x, y = x.to(device), is_defective(y).to(device)
        with torch.autocast(device):  # mixed precision: faster and lighter on the GPU
            loss = loss_fn(model(x).squeeze(1), y)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(x)
    scheduler.step()

    probs, targets = predict(val_dl)
    ap = average_precision_score(targets, probs)  # PR-AUC, does not depend on a threshold
    print(f"epoch {epoch:2d}  train loss {total_loss / len(train_ds):.3f}  val PR-AUC {ap:.3f}")
    if ap > best_ap:
        best_ap = ap
        torch.save(model.state_dict(), "model.pt")

# pick the highest threshold that still catches TARGET_RECALL of the defects on val
model.load_state_dict(torch.load("model.pt"))
probs, targets = predict(val_dl)
precision, recall, thresholds = precision_recall_curve(targets, probs)
i = np.where(recall[:-1] >= TARGET_RECALL)[0][-1]
torch.save({"weights": model.state_dict(), "threshold": float(thresholds[i])}, "model.pt")
print(f"best val PR-AUC {best_ap:.3f}, threshold {thresholds[i]:.3f}: "
      f"val recall {recall[i]:.3f}, precision {precision[i]:.3f}")
