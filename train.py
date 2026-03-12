import sys
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold

from config import CFG
from dataset import RadarDataset
from model import RadarModel
from utils import get_train_samples


USE_TQDM = sys.stdout.isatty()


samples, labels = get_train_samples(CFG.train_dir)


skf = StratifiedKFold(
    n_splits=CFG.n_folds,
    shuffle=True,
    random_state=42
)


for fold, (train_idx, val_idx) in enumerate(skf.split(samples, labels)):

    print(f"\n===== FOLD {fold} =====", flush=True)

    train_s = [samples[i] for i in train_idx]
    train_l = [labels[i] for i in train_idx]

    val_s = [samples[i] for i in val_idx]
    val_l = [labels[i] for i in val_idx]


    train_ds = RadarDataset(train_s, train_l, train=True)
    val_ds = RadarDataset(val_s, val_l, train=False)


    train_loader = DataLoader(
        train_ds,
        batch_size=CFG.batch_size,
        shuffle=True,
        num_workers=CFG.num_workers
    )


    val_loader = DataLoader(
        val_ds,
        batch_size=CFG.batch_size,
        num_workers=CFG.num_workers
    )


    model = RadarModel(CFG.num_classes).to(CFG.device)


    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)


    optimizer = optim.AdamW(
        model.parameters(),
        lr=CFG.lr,
        weight_decay=CFG.weight_decay
    )


    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=CFG.epochs
    )


    best_val_acc = 0.0


    for epoch in range(CFG.epochs):

        # ---------- TRAIN ----------

        model.train()

        train_correct = 0
        train_total = 0


        for x, y in train_loader:

            x = x.to(CFG.device)
            y = y.to(CFG.device)

            pred = model(x)

            loss = criterion(pred, y)

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()


            preds = pred.argmax(1)

            train_correct += (preds == y).sum().item()
            train_total += y.size(0)


        train_acc = train_correct / train_total


        # ---------- VAL ----------

        model.eval()

        val_correct = 0
        val_total = 0


        with torch.no_grad():

            for x, y in val_loader:

                x = x.to(CFG.device)
                y = y.to(CFG.device)

                pred = model(x)

                preds = pred.argmax(1)

                val_correct += (preds == y).sum().item()
                val_total += y.size(0)


        val_acc = val_correct / val_total


        lr = optimizer.param_groups[0]["lr"]


        print(
            f"Epoch {epoch+1}/{CFG.epochs} | "
            f"train={train_acc:.4f} | "
            f"val={val_acc:.4f} | "
            f"lr={lr:.6f}",
            flush=True
        )


        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                f"model_fold{fold}.pth"
            )

            print(
                f"Saved model_fold{fold}.pth (val={best_val_acc:.4f})",
                flush=True
            )


        scheduler.step()


print("\nTraining finished.", flush=True)