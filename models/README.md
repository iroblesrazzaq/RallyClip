# RallyClip Model Artifacts

Git tracks **manifests and checksums**, not ONNX. Weights live on GitHub Release
[`artifact-rallyclip_v0.8.1`](https://github.com/iroblesrazzaq/RallyClip/releases/tag/artifact-rallyclip_v0.8.1).

After clone:

```bash
python scripts/fetch_artifact.py
# or: PYTHONPATH=src python -m runtime.artifact fetch
```

That unpacks into `models/rallyclip_v0.8.1/` (gitignored binaries). Idempotent:
skips the network when SHA-256 already matches `SHA256SUMS`. Hash mismatch fails
closed.

## Layout

- `models/rallyclip_v0.8.1/` — **current default** (`DEFAULT_ARTIFACT_DIR`).
  Same TCN heatmap pipeline, 290-dim `v2_nearfar` features, pose and court files
  as v0.8.0 (byte-identical). New classifier and scaler trained on per-serve
  labels: every serve is its own segment, so a faulted first serve and the
  second serve come out as two clips. Decode: `merge_gap_sec` 0,
  `hybrid_min_duration_sec` 3 (keeps the ~4 s fault clips).
  Git: `manifest.json`, `SHA256SUMS`. After fetch: `model.onnx`, `scaler.json`,
  `court_lines.onnx` and the three pose ONNX files: dynamic (CPU), static 544x960
  (CoreML), and the same static model at batch 2 (`-static-b2.onnx`), which runs
  each frame and its far-court crop in one CoreML call.
- `models/rallyclip_v0.8.0/` — the previous default: cleaned point-level labels
  (epoch 35), decode merges points less than 5 s apart.
- `models/rallyclip_v0.6.1/` — an older bundle: the v0.6.0 classifier plus
  the batch-2 pose file.
- `models/rallyclip_v0.6.0/` — an older bundle (no batch-2 pose file).
- `models/rallyclip_v0.5.0/manifest.json` — the previous default: v1 (362-dim)
  features, full-frame slots.
- `models/rallyclip_v0.4.0/manifest.json` — classic bidirectional LSTM +
  hysteresis. Kept so pipeline-resolution tests do not need the old LSTM ONNX.
- `models/rallyclip_v0.3.1/manifest.json` / `models/rallyclip_v0.1.0_legacy/manifest.json`
  — historical contracts only.

Pose ONNX lives **once**, only in the current (v0.8.1) zip.

The Mac DMG embeds `models/rallyclip_v0.8.1/` at build time
(`RallyClip.spec`). The packaged app does **not** download weights at launch.

To pack a new zip from a complete local folder:

```bash
scripts/release/pack_artifact.sh dist/
```
