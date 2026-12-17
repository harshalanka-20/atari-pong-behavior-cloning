# Portable policy

pong_policy.safetensors stores the exact final CNN's ten float32 parameter tensors. The original checkpoint's source SHA-256, byte length, model configuration and exported file SHA-256 are recorded in manifest.json. The direct-storage converter accepts only the original known archive member and checks its hash, never executing its pickle instructions. See src/prepare_model.py.

probe_logits.json contains reference logits from two deterministic synthetic inputs (all-zero and repeating 0–255 pixel pattern), independently calculated using NumPy. They are a numerical check, not a performance metric.
