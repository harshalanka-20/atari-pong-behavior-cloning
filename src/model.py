"""CNN from the original Pong behavior-cloning experiment."""
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from .prepare_model import manifest, verify_portable, ROOT


class CNNPolicyNet(nn.Module):
    def __init__(self, num_actions=6):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(64*7*7, 512)
        self.fc2 = nn.Linear(512, num_actions)

    def forward(self, x):
        x=x.float()/255.0
        x=F.relu(self.conv1(x))
        x=F.relu(self.conv2(x))
        x=F.relu(self.conv3(x))
        x=F.relu(self.fc1(torch.flatten(x, start_dim=1)))
        return self.fc2(x)


def device_for(requested="auto"):
    if requested=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if requested=="auto" else requested)


def load_policy(device, path=None):
    path=Path(path) if path else ROOT/"models"/manifest()["weights"]
    if path == ROOT/"models"/manifest()["weights"]:
        verify_portable(path,manifest())
    model=CNNPolicyNet()
    model.load_state_dict(load_file(str(path),device="cpu"),strict=True)
    return model.to(device).eval()
