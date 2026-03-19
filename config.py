import os
import torch

class CFG:

    data_root = "/home/tinhanh/projects/ISLR2026/data"

    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "val")
    test_dir = os.path.join(data_root, "test")

    num_classes = 126

    batch_size = 64
    epochs = 80

    lr = 1e-4
    weight_decay = 1e-4

    num_workers = 4

    device = "cuda" if torch.cuda.is_available() else "cpu"

    n_folds = 5

    log_file = "train_log.txt"