# Removing people and vehicles from lidar maps

I used MapMOS to find moving objects and Mask R-CNN to catch parked vehicles and people standing still. Together they reached 75.9% point IoU on 35 labelled scans.

[Report](reports/report/project_report.pdf) ([Typst](reports/report/project_report.typ)) · [Slides](reports/presentation/slides.pdf) ([Typst](reports/presentation/slides.typ))

The scripts need the lab recordings, calibration files, Python environments and model weights. These are stored separately.

```bash
./run_all.sh full60_d008_0923_1344_c002
third_party/envs/dyn/bin/python evaluate.py
```

The first command saves `map_clean.ply` and `map_removed.ply`. The second scores saved predictions for the labelled clips. For the MapMOS baseline, run `network/predict.py` with the recording name and `--original` in the MapMOS environment.
