"""Train the original CNN behavior-cloning architecture with the original split."""
import argparse
import csv
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from safetensors.torch import save_file
from .data import datasets
from .model import CNNPolicyNet,device_for
from .prepare_model import ROOT


def epoch(model, loader, device, optimizer=None):
    is_training=optimizer is not None
    model.train(is_training)
    criterion=torch.nn.CrossEntropyLoss()
    loss_total=correct=total=0
    with torch.set_grad_enabled(is_training):
        for x,y in loader:
            x=x.to(device);y=y.to(device)
            if is_training: optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=criterion(logits,y)
            if is_training:
                loss.backward()
                optimizer.step()
            loss_total+=float(loss.item())*len(y)
            correct+=int((logits.argmax(1)==y).sum().item())
            total+=len(y)
    return {"loss":loss_total/total,"accuracy":correct/total,"examples":total}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--output",type=Path,default=ROOT/"runtime"/"training")
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.lr<=0: p.error("Invalid training settings.")
    a.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed)
    device=device_for(a.device)
    train,val=datasets(a.data)
    print(f"Train={len(train)}, validation={len(val)}, device={device}")
    train_loader=DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(val,batch_size=a.batch_size,shuffle=False,num_workers=0)
    model=CNNPolicyNet().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    best=-1
    with (a.output/"training_log.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["epoch","train_loss","train_accuracy","val_loss","val_accuracy"])
        writer.writeheader()
        for i in range(1,a.epochs+1):
            tr=epoch(model,train_loader,device,opt);va=epoch(model,val_loader,device)
            row={"epoch":i,"train_loss":tr["loss"],"train_accuracy":tr["accuracy"],"val_loss":va["loss"],"val_accuracy":va["accuracy"]}
            writer.writerow(row);f.flush();print(json.dumps(row),flush=True)
            if va["accuracy"]>best:
                best=va["accuracy"]
                save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(a.output/"best.safetensors"))
    print("Best validation accuracy:",best)

if __name__=="__main__":
    main()
