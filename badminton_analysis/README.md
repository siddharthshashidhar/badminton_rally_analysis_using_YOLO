# Badminton shot recognition and rally analysis (Group 37)

Takes ordinary badminton video, tracks one player with YOLO11-pose, extracts kinematic features
(wrist speed, elbow angle and velocity, shoulder angle and width, contact height), and classifies each
stroke (smash, clear, drop, drive, lift) with a Random Forest trained on the VideoBadminton dataset.
Strokes are grouped into rallies (shot sequence, length, tempo, transition matrix).

**Live demo:** <PASTE YOUR STREAMLIT LINK HERE>

## Use the web app
1. Add a video (or pick a sample clip).
2. A pop-up opens: drag a box around the player's court area (include the feet), press "Use this area".
3. Press **Analyze**. Results: annotated video, strokes table, rallies, transitions, swing-detection plot.

## Run it on your own computer
```
git clone <THIS REPO URL>
cd <repo folder>
python -m venv venv
venv\Scripts\activate          # Linux/Mac: source venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
(First run downloads the small YOLO model automatically. Python 3.11 or 3.12 recommended.)

## Pipeline scripts (src/)
`00_prepare_dataset.py` labels + split by recording date, `01c_batch_pose.py` pose extraction,
`02_features.py` features, `03_train.py` Random Forest + 1D-CNN, `05_rally_summary.py` rally analysis,
`06_demo.py` command-line demo. Dataset videos are not included (see VideoBadminton, Li et al.).

## Limits
2-D pose at 30 fps, five shot classes, modest accuracy on held-out sessions (macro-F1 about 0.4), swings found from
wrist-speed peaks (slow shots can be missed), trained on one dataset's camera view. Prototype.
