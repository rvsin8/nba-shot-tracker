# NBA Shot Tracker

I built this prototype to turn a basketball clip into an inspectable video:
players, ball trajectory, shooter/flight candidates, and a heuristic image-space
rim region. It is not a validated shot adjudicator.

## Run with authorized local footage

Use Python 3.11 or 3.12. Install a suitable PyTorch build for your machine, then
the dependencies. Obtain an official, trusted YOLOv8m checkpoint via
[Ultralytics' YOLOv8 model documentation](https://docs.ultralytics.com/models/yolov8/);
review its [license](https://www.ultralytics.com/license) for your intended use.
The CLI now requires a local checkpoint and does not implicitly download it.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/shooter_detect.py --video /path/to/authorized.mp4 \
  --weights /path/to/yolov8m.pt --out output/annotated.mp4 --csv output/trajectory.csv
```

`src/detect_player.py` is the simpler player/rim overlay entry point, with the
same local `--weights` option. See `--help` for optional hoop region. Output
paths should be new and different from the input.

### Timing repair

Media timestamps (OpenCV POS_MSEC) drive velocity in pixels/second. Repeated,
missing or non-monotonic times fall back to nominal FPS and are labeled
`timestamp_source` in the CSV; if FPS is also unavailable, 30 Hz is explicitly
assumed. At uninterrupted regular 30 Hz, four-reference-point smoothing and
hysteresis preserve the old 18/10 pixels/frame thresholds as 540/300 pixels/sec.
Prediction expires after approximately 0.333 seconds rather than a count of
input frames. CSV `ball_speed` and `dy` retain 30-Hz-equivalent units for
compatibility; new fields `ball_speed_px_s`, `vertical_velocity_px_s` and
`timestamp_s` carry actual time units. Output MP4 uses nominal constant FPS;
for variable-rate footage the CSV is the timing record. Other frame-count
heuristics (player lock/rim refresh/visual highlight) and image resolution
effects remain limitations.

```sh
python -m unittest discover -s tests -v
```

Tests cover 30-Hz equivalence, timestamp fallback, varying rates, irregular
timing, prediction horizon, and actual synthetic MP4 processing through the
annotator at 30 and 60 FPS using supplied detector boxes. They do **not** test
YOLO accuracy or real-game recognition. Original footage, model weights and
human annotations were not included in the repository.

### Rights-reviewed candidate validation footage (not original data)

- [Kobe Bryant warm-up free throw](https://commons.wikimedia.org/wiki/File:Kobe_Bryant.ogv)
  — randychiu, 18 Feb 2009, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
- [Hook-shot demonstration, PLOS ONE S2 Video](https://commons.wikimedia.org/wiki/File:Basketball-Shot-Types-and-Shot-Success-in-Different-Levels-of-Competitive-Basketball-pone.0128885.s002.ogv)
  — Erčulj F and Štrumbelj E (2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
  [article DOI](https://doi.org/10.1371/journal.pone.0128885).

On December 22, both originals were downloaded locally and decoded in full:
114 and 120 frames respectively; all 234 OpenCV media timestamps were monotonic.
See [exact SHA-256 hashes and provenance](docs/media-provenance.json). This is a
real-video decode/timing check only; no YOLO inference was run on them.
These are separate public videos, not the original project's input and not
labeled evaluation data. Use the page attribution and inspect local bytes;
these clips alone cannot establish broadcast-game performance. No clips or
weights are bundled or automatically fetched. Label release/rim-crossing and
miss events independently, freeze held-out games, and report event precision
and recall, timestamp error, missing detections and false-positive rates.

[Shot Clock review](https://github.com/rvsin8/nba-shot-tracker/tree/ux/shot-audit-dec21)
and [FAILURELOOP](https://github.com/rvsin8/failureloop) are separate projects.
No integration or deployment is implied.
