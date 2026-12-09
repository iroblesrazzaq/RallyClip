# RallyClip

RallyClip is an open-source tool for tennis video segmentation. It extracts rally/point intervals from full match footage and outputs a segmented video plus optional CSV timestamps.

## To run

**macOS with an M-series chip (M1, M2, M3, …)**

Install the desktop app from [GitHub Releases](https://github.com/iroblesrazzaq/RallyClip/releases).

Open the DMG and drag RallyClip into Applications. The native app requires macOS
14 or newer and Apple Silicon. Choose a video or a folder of consecutive MP4
clips; review points, save boundary edits, then export a video, selected
highlights, separate point videos, or CSV timestamps. Keep original footage
available for playback and full-quality export.

**Windows, Linux, and Intel Macs**

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you do not have it (`brew install uv`, or the installer on that page). uv will create a local environment and can install Python 3.10+.

```bash
git clone --depth 1 --single-branch https://github.com/iroblesrazzaq/RallyClip.git
cd RallyClip
uv sync --extra cpu
uv run python scripts/fetch_artifact.py
uv run rallyclip gui
```

That starts a local backend and opens RallyClip in your browser at `http://127.0.0.1:8000` (or the next free port). Leave the terminal open while you use it.

NVIDIA GPU with CUDA:

```bash
uv sync --extra gpu
uv run rallyclip gui
```

Do not combine the `cpu` and `gpu` extras — they install conflicting ONNX Runtime wheels.

CLI, training, and extra install notes live in [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).

## Recent + upcoming features
- improved court detector + model performance:
    - I switched the old heuristic CV court detector with a new deep learning model. Here's a case where the old one failed and the new one kills it:
      ![Old heuristic court detector vs new DL court model, diagonal view](docs/images/court_old_vs_new_diagonal.jpg)
    - As you can see, the old one failed on diagonal videos, and the new one does great on them (likely an effect of including image rotations in our augmentation scheme).
    - The new detector is also just more accurate than the old one:
      ![Old heuristic court detector vs new DL court model, behind-the-baseline view](docs/images/court_old_vs_new_baseline.jpg)

      Also, we have the net and the far baseline now, which is useful for filtering across multiple YOLO windows.
    - arch-wise, using a pretrained HRNet base (to maintain high resolution court line features)
    - objective: model outputs 5 heatmaps of 128x72 pixels, each with a line (near and far baselines, doubles sidelines, and the net line (bottom of the net).
          - the ground truth is the actual line segment where each target is exp(-d^2/2), where d is the distance from a given pixel to the nearest point on the line segment. This means that on the line segment, the target is about 1, and it goes to zero pretty fast as we move away from the line. Then, we do BCE over each pixel in our 5 output maps, weighting line pixels more heavily.
    - the super cool part is that I had opus 5.5 label a bunch of court images and it was scarily accurate (very few cases where human could do better). So I could automate my data labelling :). 
- iOS mobile app beta coming soon
- doubles support (actually coming soon now, latest singles model can perform ok on doubles due to yolo window filtering top and bottom half of court to distinguish players on near vs far side of court).



## Current release status
The current public stable desktop release is `v0.8.0'. The models (court detector, temporal pose convnent) are available in the model artifact to 1. decrease size of dmg and 2. allow people to download latest model without using macOS: 
[model artifact](https://github.com/iroblesrazzaq/RallyClip/releases/tag/artifact-rallyclip_v0.8.0)

## Stuff I'm thinking about
Current non-user-facing features and long term ideas
- OPTIMIZE TF OUTTA THE MODELS TO MAKE THEM FASTER AND BETTER!!!! (always)
- Match scoring: seems pretty hard. Will need a rework of architecture to track way more stuff (need player identity, tracking who won point, which will require many more models + labelled data I don't have)
- iOS: have put this off for a long time but maybe I'll get to it. Main reason I haven't is b/c I don't have a passion for iOS, but might as well throw up the inshallah to claude.
- Creating a dataset of user matches that are labelled correctly (user needs to go over and check and correct etc). Have to think through how to do it b/c need ppl to annotate in standardized way and byzantine/arbitrarily bad labels from very small subset can tank model perf. Trying to think of a way where I don't have to watch through every match - could do some loss/gradient methods where we only keep data without large loss spike or large unique gradient direction? Think this would be cool. 
