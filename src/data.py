"""Local-only demonstration data restoration and the original seeded split."""
from __future__ import annotations
import argparse
import hashlib
import shutil
from pathlib import Path
from zipfile import ZipFile
from .prepare_model import ROOT

PREFIX = "ping_pong/homework4_venkatasaiharshalanka_musaibalirahil/data/"
SPECS = {
 "pong_actions.pt": (977909, 0x671d1cb7),
 "pong_observations.pt": (1722907086, 0xdf17c20f),
}
NUM_EXAMPLES = 15261


def restore(archive, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with ZipFile(archive) as z:
        for filename,(size,crc) in SPECS.items():
            info=z.getinfo(PREFIX+filename)
            if (info.file_size,info.CRC)!=(size,crc):
                raise ValueError(f"Unexpected original archive member {filename}")
            dest=output/filename
            if dest.exists():
                raise FileExistsError(f"Refusing to overwrite {dest}; use a fresh directory.")
            tmp=dest.with_suffix(".tmp")
            try:
                with z.open(info) as source,tmp.open("wb") as target:
                    shutil.copyfileobj(source,target,1024*1024)
                if tmp.stat().st_size!=size:
                    raise ValueError("Incomplete extraction.")
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
            print(f"Restored {filename}: {size:,} bytes",flush=True)


def datasets(directory):
    import torch
    from torch.utils.data import TensorDataset,random_split
    directory=Path(directory)
    observations=torch.load(directory/"pong_observations.pt",map_location="cpu",weights_only=True,mmap=True)
    actions=torch.load(directory/"pong_actions.pt",map_location="cpu",weights_only=True,mmap=True)
    if not torch.is_tensor(observations) or not torch.is_tensor(actions):
        raise ValueError("Expected tensor archives.")
    if tuple(observations.shape)!=(NUM_EXAMPLES,84,84,4):
        raise ValueError(f"Unexpected image shape: {observations.shape}")
    if tuple(actions.shape)!=(NUM_EXAMPLES,) or actions.min().item()<0 or actions.max().item()>5:
        raise ValueError("Unexpected actions or action labels.")
    # Preserve the original NHWC -> NCHW transform without materializing the
    # entire 1.7 GB dataset in RAM. DataLoader builds contiguous minibatches.
    observations=observations.permute(0,3,1,2)
    data=TensorDataset(observations,actions.long())
    n=int(.9*len(data))
    return random_split(data,[n,len(data)-n],generator=torch.Generator().manual_seed(42))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,default=ROOT/"data")
    a=p.parse_args();restore(a.archive,a.output)

if __name__=="__main__":
    main()
