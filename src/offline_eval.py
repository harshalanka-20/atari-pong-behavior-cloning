"""Re-evaluate action agreement on the original seeded validation partition."""
import argparse
import json
from pathlib import Path
from torch.utils.data import DataLoader
from .prepare_model import ROOT
from .model import device_for,load_policy
from .data import datasets
from .train import epoch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--output",type=Path,default=ROOT/"runtime"/"validation.json")
    a=p.parse_args()
    if a.batch_size<1: p.error("Batch size must be positive.")
    device=device_for(a.device)
    _,val=datasets(a.data)
    model=load_policy(device)
    result={"partition":"original seed-42 random validation split (used for model selection)",
            **epoch(model,DataLoader(val,batch_size=a.batch_size,num_workers=0),device)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
