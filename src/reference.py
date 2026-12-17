"""Independent NumPy forward check of the exactly extracted policy weights."""
import json
import struct
from pathlib import Path
import numpy as np
from .prepare_model import manifest, verify_portable, ROOT


def tensor_arrays(path):
    verify_portable(path,manifest())
    raw=Path(path).read_bytes()
    n=struct.unpack_from("<Q",raw)[0]
    header=json.loads(raw[8:8+n])
    arrays={}
    for name,item in header.items():
        if name=="__metadata__": continue
        a,b=item["data_offsets"]
        arrays[name]=np.frombuffer(raw[8+n+a:8+n+b],dtype="<f4").reshape(item["shape"])
    return arrays


def conv(x,w,b,stride):
    # Explicit NCHW sliding windows, same cross-correlation as torch Conv2d.
    windows=np.lib.stride_tricks.sliding_window_view(x,w.shape[-2:],axis=(-2,-1))
    windows=windows[:,:,::stride,::stride,:,:]
    n,c,h,k,kh,kw=windows.shape
    matrix=windows.transpose(0,2,3,1,4,5).reshape(n*h*k,c*kh*kw)
    out=matrix@w.reshape(w.shape[0],-1).T+b
    return np.maximum(out.reshape(n,h,k,w.shape[0]).transpose(0,3,1,2),0)


def reference_logits(batch,weights):
    x=batch.astype(np.float32)/255.0
    for index,stride in enumerate((4,2,1),1):
        x=conv(x,weights[f"conv{index}.weight"],weights[f"conv{index}.bias"],stride)
    x=np.maximum(x.reshape(len(x),-1)@weights["fc1.weight"].T+weights["fc1.bias"],0)
    return x@weights["fc2.weight"].T+weights["fc2.bias"]


def probe_inputs():
    return np.stack([np.zeros((4,84,84),dtype=np.uint8),
           (np.arange(4*84*84).reshape(4,84,84)%256).astype(np.uint8)])


def main():
    weights=tensor_arrays(ROOT/"models"/manifest()["weights"])
    result=reference_logits(probe_inputs(),weights)
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite probe logits.")
    print(json.dumps(result.tolist()))

if __name__=="__main__":
    main()
