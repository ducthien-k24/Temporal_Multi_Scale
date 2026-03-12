import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CFG
from dataset import RadarDataset
from model import RadarModel
from utils import get_val_samples


def shift_time(x,shift):

    if shift==0:
        return x

    out = torch.zeros_like(x)

    if shift>0:
        out[:,:,shift:,:] = x[:,:,:-shift,:]
    else:
        out[:,:,:shift,:] = x[:,:,-shift:,:]

    return out


def main():

    samples = sorted(get_val_samples(CFG.val_dir))

    dataset = RadarDataset(samples,labels=None,train=False)

    loader = DataLoader(
        dataset,
        batch_size=CFG.batch_size,
        shuffle=False,
        num_workers=CFG.num_workers
    )


    models = []

    for f in range(CFG.n_folds):

        m = RadarModel(CFG.num_classes)

        m.load_state_dict(torch.load(f"model_fold{f}.pth",map_location="cpu"))

        m = m.to(CFG.device)

        m.eval()

        models.append(m)


    preds = []


    with torch.no_grad():

        for x in tqdm(loader):

            x = x.to(CFG.device)

            logits = []


            for m in models:

                out1 = m(x)

                out2 = m(shift_time(x,2))

                out3 = m(shift_time(x,-2))

                logits.append((out1+out2+out3)/3)


            logits = torch.stack(logits).mean(0)

            p = logits.argmax(1).cpu().numpy().tolist()

            preds.extend(p)


    ids = []

    for s in samples:

        sid = int(os.path.basename(s).split("_")[1])

        ids.append(sid)


    df = pd.DataFrame({

        "id":ids,
        "Pred":preds

    }).sort_values("id").reset_index(drop=True)


    df.to_csv("submission.csv",index=False)


    print("Saved submission.csv")


if __name__=="__main__":

    main()