import os, random, torch, torchvision as tv
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

DATA_DIR = "data/asl_alphabet_train"
BATCH    = 64
EPOCHS   = 5
DEVICE   = "mps" if torch.backends.mps.is_available() else "cpu"   # Apple‑silicon GPU

tfm = Compose([Resize((64,64)),
               ToTensor(),
               Normalize([0.5]*3, [0.5]*3)])

def main():
    ds      = tv.datasets.ImageFolder(DATA_DIR, transform=tfm)
    idxs    = list(range(len(ds))); random.shuffle(idxs)
    split   = int(0.8*len(ds))
    train_ds, val_ds = (torch.utils.data.Subset(ds, idxs[:split]),
                        torch.utils.data.Subset(ds, idxs[split:]))

    train_ld = DataLoader(train_ds, BATCH, shuffle=True,  num_workers=4, persistent_workers=True)
    val_ld   = DataLoader(val_ds,   BATCH, shuffle=False, num_workers=4, persistent_workers=True)

    model = tv.models.mobilenet_v3_small(num_classes=29).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(EPOCHS):
        model.train()
        for i,(x,y) in enumerate(train_ld,1):
            x,y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); loss = loss_fn(model(x),y); loss.backward(); opt.step()
            if i%1==0: print(f"Ep {ep+1} – {i} batches")
        model.eval(); correct=total=0
        with torch.no_grad():
            for x,y in val_ld:
                x,y = x.to(DEVICE), y.to(DEVICE)
                correct += (model(x).argmax(1)==y).sum().item(); total+=y.size(0)
        print(f"Ep {ep+1}/{EPOCHS}  val acc {correct/total:.3f}")

    torch.save(model.state_dict(),"asl_mobilenet.pth")
    print("model saved")

if __name__ == "__main__":
    torch.set_num_threads(8)
    main()


