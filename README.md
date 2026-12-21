# NBA Shot Tracker

> **Current review:** [Shot Clock](https://github.com/rvsin8/nba-shot-tracker/tree/ux/shot-audit-dec21) — timestamp pairing audit with synthetic examples and brute-force test coverage; browser UI not verified. Review commit `5b9bc9a4`. This is a separate branch; the default source and any hosted release are not replaced.

I built this prototype to turn a basketball clip into something easier to review: an overlay of who was near the ball, how the ball moved, and what the code thinks happened at the rim.

![Illustrated pipeline from a basketball clip, through detection and rules, to annotated video and CSV](docs/shot-tracker-pipeline.svg)

## Try it with your own footage

Use a short clip you have permission to process. This repo does not include game footage, annotations, or model weights. The scripts use the pretrained Ultralytics checkpoint `yolov8m.pt`, which may download on first run.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install ultralytics opencv-python numpy

python src/shooter_detect.py \
  --video path/to/input.mp4 \
  --out output/annotated.mp4 \
  --csv output/trajectory.csv
```

Use `python src/shooter_detect.py --help` for the optional hoop-region setting. [`detect_player.py`](src/detect_player.py) is the simpler annotation entry point.

## What I implemented

- Use YOLO tracking for players and detections for the ball. Estimate the rim separately using color and geometry in OpenCV, with an optional manual region.
- Smooth the ball trajectory, estimate possession from proximity, and use motion and rim-crossing rules to infer shot events. These are heuristic estimates, not ground truth.
- Render the evidence on the clip, with an optional trajectory CSV for inspection.

## What I would check next

The shot trigger uses frame-to-frame pixel displacement, so the same physical movement can behave differently at different frame rates. Occlusion, broadcast cuts and a misdetected hoop are also failure modes. There is no labeled game-footage accuracy or throughput benchmark in this repo; I’m not claiming validated make/miss accuracy or real-time speed.

[FAILURELOOP](https://github.com/rvsin8/failureloop) is my separate workbench for reviewing and replaying vision mistakes. The next step is to freeze labeled basketball clips there, including matched frame-rate cases, and compare a revised detector against this version on the same clips. That integration has not been implemented.
