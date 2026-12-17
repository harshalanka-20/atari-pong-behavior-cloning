# Visual Imitation Learning for Atari Pong

A CNN-based **behavior cloning** policy trained on recorded Pong observations and demonstrated actions. The agent maps four preprocessed grayscale frames to one of six discrete actions. Training uses supervised cross-entropy, not reinforcement-learning reward optimization.

**Author:** Venkata Sai Harsha Lanka — individual Pong implementation and training within a collaborative CS541 Deep Learning coursework submission at Worcester Polytechnic Institute.

## Model and training configuration

| Component | Configuration |
|---|---|
| Input | Four 84 × 84 grayscale frames |
| CNN | 32, 64, 64 channels (kernels 8, 4, 3; strides 4, 2, 1) |
| Classifier | 512-unit dense layer, six action logits |
| Trainable parameters | 1,687,206 |
| Dataset | 15,261 recorded observation/action examples |
| Split | 13,734 training / 1,527 validation; seed 42 |
| Optimization | Adam, learning rate 0.0001, batch size 16, 50 configured epochs |
| Checkpoint selection | Highest validation action accuracy in the original training loop |

The original archive contains the trained policy but no recorded accuracy or rollout log. Those numbers are not invented here. The included action-distribution CSV is derived from the original labels: the most frequent action accounts for about 48.2% of all demonstrations. That is a dataset-wide descriptive baseline, not a measured validation accuracy or game score.

## Quick start

Python 3.11 recommended.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v

The repository includes the final models/pong_policy.safetensors converted byte-for-byte from the original verified CNN tensor storages. There is no need to download the demonstration dataset or retrain to run inference. No ROM, emulator, original video frame, or game artwork is distributed by this project. The simulation uses the installed Arcade Learning Environment dependency.

### Actual game evaluation

    python -m src.evaluate --agent all --episodes 3 --seed 42 --max-steps 5000 --device auto

This runs the trained behavior-cloning agent and a random policy on the same episode seeds. Results go under runtime/evaluation. The smaller run is an integration test, not a reliable performance estimate. Returns are cumulative environment rewards and episodes that reach the step limit are marked truncated.

See the actual policy play in a local emulator window:

    python -m src.evaluate --agent clone --episodes 1 --seed 42 --render

Or record the first requested episode, regardless of outcome:

    python -m src.evaluate --agent clone --episodes 1 --seed 42 --record

The video appears at runtime/evaluation/clone/first_episode.mp4. Rendering depends on local ALE display and graphics support.

### Local-only validation / retraining (optional)

Only if you have the authorized original assignment archive, restore the two recorded demonstration tensors locally. This uses about 1.73 GB of disk space and does not extract any unrelated coursework.

    python -m src.data --archive "C:\path\to\ping_pong.zip"
    python -m src.offline_eval --device auto

The validation reproduces the random seed-42 partition used by the original model-selection code. It is **not** an independent test set; temporally adjacent transitions can occur across the random partition.

To train a new policy (does not overwrite the submitted checkpoint):

    python -m src.train --epochs 50 --device auto

The new training log and best policy are saved under runtime/training. The original demonstration tensors are ignored by Git.

## Environment compatibility

The original playback script used PongNoFrameskip-v4 and four-frame stacking. The updated runner calls ALE/Pong-v5 with frame skip 1, action repeat probability 0.0, and the minimal action set, then applies AtariPreprocessing (frame skip 4, 84 × 84 grayscale, no observation scaling) and FrameStackObservation. The explicit settings are meant to match the original configuration rather than silently use v5 defaults.

References: [ALE Pong environment](https://ale.farama.org/environments/pong/) · [Gymnasium Atari preprocessing](https://gymnasium.farama.org/main/api/wrappers/misc_wrappers/).

## Project layout

- src/model.py — original CNN architecture.
- src/environment.py — ALE compatibility configuration.
- src/evaluate.py — matched-seed rollout and video recording.
- src/data.py, src/train.py, src/offline_eval.py — local data restoration, training and evaluation.
- src/prepare_model.py — exact checkpoint conversion without executing pickle instructions.
- src/reference.py — independent NumPy forward-check implementation.
- models/ — portable trained policy, provenance and reference probe logits.
- results/ — aggregate demonstration action counts.
- tests/ — integrity, numerical and metric checks.

## Validation and limitations

The exact checkpoint's tensor shapes, SHA-256 provenance, byte layout, parameter count, finite values and NumPy forward pass were checked independently. The provided PyTorch parity test verifies the SafeTensors loader against the two stored synthetic probe outputs once PyTorch and SafeTensors are installed.

Behavior cloning can fail under distribution shift because the agent's own actions can move it away from demonstrated states. Action agreement is not equivalent to game reward; a random split may overstate generalization on sequential data. No original logged game score, fresh emulator benchmark, or independent validation result is claimed in this repository.

See [validation notes](docs/validation.md).

## Verified Policy Evaluation

Evaluated locally using 10 matched episode seeds (42-51).

| Metric | Random Policy | Behavior Cloning |
|---|---:|---:|
| Mean Reward | -20.5 | 14.1 |
| Best Reward | -19 | 21 |
| Worst Reward | -21 | 10 |
| Positive-Return Episodes | 0/10 | 10/10 |
| Truncated Episodes | 0 | 0 |

The trained policy improved mean reward by 34.6 points over the
random baseline. These results describe a 10-episode evaluation
and do not establish generalization to all possible game seeds.

