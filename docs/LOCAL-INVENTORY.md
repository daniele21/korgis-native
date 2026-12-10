# KN-04 — Read-only operator inventory
Run only while no heavy benchmark/hash is active. Script does not load model, run DS4, write files, download weights or send data anywhere. Full hash reads the existing GGUF once; omit --hash-model for quick metadata preview. Review JSON before sharing. Source revision does not prove a pre-existing binary was compiled from it.

From the wave-0 branch checkout:
```bash
python3 scripts/inventory.py \
  --ds4-root "$HOME/Personal/ds4-qwen4" \
  --model "$HOME/Personal/ds4-qwen4/gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf" \
  --hash-model
```
Exit 2 = pin mismatch, tracked changes or incomplete hash; preserve evidence and reconcile, never force source revision. Follow up with GPU/SSD identity (redact serial numbers/paths), tensor metadata and artifact lineage, exact build identity. KN-04 is BLOCKED pending physical inventory. No remote permission changes.
