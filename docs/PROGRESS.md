# PROGRESS — overwrite me at every session end

_Last updated: 2026-12-20 (session: ship v0.8.1, the per-serve model)._

## Repo state

- `main` ships app **v0.8.0** (artifact `artifact-rallyclip_v0.8.0`).
- This branch, `feat/model-v0.8.1-perserve`, makes `rallyclip_v0.8.1` the
  default artifact and bumps the version to 0.8.1. Nothing else changes in the
  runtime: pose, court model and features are byte-identical to v0.8.0.
- Do not merge; the user merges.

## What v0.8.1 changes

- Classifier and scaler trained on per-serve labels (each serve is its own
  segment; faults end at contact + 2 s), 33 SwingVision + 6 YouTube videos,
  epoch 65.
- Decode: `merge_gap_sec` 0 (was 5) and `hybrid_min_duration_sec` 3 (was 4).
  A faulted first serve shows up as its own ~4 s clip; the user chose this.
- Held-out test (10 videos, scored once): per-serve F1 0.535 vs 0.312 for
  v0.8.0, better on 10/10 videos. See DECISIONS.md 2026-12-20.
- Golden regenerated: 4.992-23.471 -> 5.208-23.465.

## Release order

1. Publish the prerelease `artifact-rallyclip_v0.8.1` with
   `rallyclip_v0.8.1.zip` (from `scripts/release/pack_artifact.sh`). CI fetches
   it, so this comes before the PR's CI can pass.
2. PR from this branch; the user merges.
3. Tag `v0.8.1` on main; the Release workflow builds, signs and notarizes the
   DMG.

## Next steps

- Interactive check of fault clips in the native app (Edit Points merge works
  on them).
- `ps1280` (pose at 1280) is still extracting poses in
  `training_data_perserve/`; it changes the pose contract, so it is not a
  v0.8.x candidate without a new decision.
