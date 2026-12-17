"""Convert the exact known checkpoint without executing pickle code."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import math
import struct
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "manifest.json"
# Inspected the original checkpoint's static tensor metadata: each parameter
# is stored in its own little-endian contiguous FloatStorage, with offset 0.
TENSOR_SHAPES = {
    "conv1.weight": (32,4,8,8), "conv1.bias": (32,),
    "conv2.weight": (64,32,4,4), "conv2.bias": (64,),
    "conv3.weight": (64,64,3,3), "conv3.bias": (64,),
    "fc1.weight": (512,3136), "fc1.bias": (512,),
    "fc2.weight": (6,512), "fc2.bias": (6,),
}


def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def read_source(archive, spec):
    with ZipFile(archive) as z:
        i = z.getinfo(spec["source_member"])
        if i.file_size != spec["source_bytes"]:
            raise ValueError("Original checkpoint length differs from the manifest.")
        data = z.read(i)
    if hashlib.sha256(data).hexdigest() != spec["source_sha256"]:
        raise ValueError("Original checkpoint digest differs from the manifest.")
    return data


def convert(archive, destination):
    spec = manifest()
    source = read_source(archive, spec)
    header = {"__metadata__": {
        "source_sha256": spec["source_sha256"],
        "author": spec["author"],
        "description": "Behavior cloning CNN policy"
    }}
    buffers = []
    offset = 0
    # The exact source hash restricts this direct storage mapping to the known
    # checkpoint; this is NOT a generic PyTorch pickle deserializer.
    with ZipFile(io.BytesIO(source)) as z:
        if z.read("model_beh_clone/byteorder") != b"little":
            raise ValueError("Expected little-endian tensor storage.")
        for index, (name, shape) in enumerate(TENSOR_SHAPES.items()):
            b = z.read(f"model_beh_clone/data/{index}")
            if len(b) != math.prod(shape)*4:
                raise ValueError(f"Unexpected byte size for {name}.")
            header[name] = {"dtype":"F32", "shape":list(shape), "data_offsets":[offset,offset+len(b)]}
            buffers.append(b)
            offset += len(b)
    h = json.dumps(header,separators=(",",":")).encode("utf-8")
    h += b" " * (-len(h) % 8)
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        out.write(struct.pack("<Q",len(h)))
        out.write(h)
        for b in buffers:
            out.write(b)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def verify_portable(path, spec):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["weights_sha256"]:
        raise ValueError("Portable model digest mismatch.")
    n = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:8+n])
    if header.pop("__metadata__")["source_sha256"] != spec["source_sha256"]:
        raise ValueError("Portable model provenance mismatch.")
    if set(header) != set(TENSOR_SHAPES):
        raise ValueError("Unexpected tensor keys.")
    offset = 0
    for name, dims in TENSOR_SHAPES.items():
        length = math.prod(dims)*4
        if header[name] != {"dtype":"F32", "shape":list(dims), "data_offsets":[offset,offset+length]}:
            raise ValueError("Invalid tensor layout.")
        offset += length
    if 8+n+offset != len(raw):
        raise ValueError("Invalid trailing bytes.")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT/"models"/"pong_policy.safetensors")
    args = p.parse_args()
    digest = convert(args.archive,args.output)
    verify_portable(args.output,manifest())
    print("Verified:",args.output)
    print("SHA-256:",digest)

if __name__=="__main__":
    main()
