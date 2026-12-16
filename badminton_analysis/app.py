"""
Web front end for the badminton shot recognition project.

Run locally (from the badminton_analysis folder):
    python -m streamlit run app.py
Use 'python -m streamlit', not 'streamlit': Windows Application Control can block streamlit.exe.
"""
import base64
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

st.set_page_config(page_title="Badminton Shot Analysis", page_icon="🏸", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
.block-container {padding-top: 2.9rem; padding-bottom: 0.4rem; max-width: 100%;}
footer, #MainMenu {visibility: hidden;}
[data-testid="stMetricValue"] {font-size: 1.45rem;}
[data-testid="stMetric"] {padding: 0;}
h3 {margin: 0; padding: 0;}
</style>""", unsafe_allow_html=True)

_picker = components.declare_component("roi_picker", path=str(ROOT / "components" / "roi_picker"))


# ------------------------------------------------------------------ helpers
@st.cache_resource
def load_demo_module():
    spec = importlib.util.spec_from_file_location("demo06", ROOT / "src" / "06_demo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@st.cache_resource
def load_classifier():
    """Load the trained Random Forest. models/model_data.npz is a small copy of the training features
    (refreshed from features/features.npz when that exists) so the app also works after deployment."""
    small = Path("models/model_data.npz")
    if Path("features/features.npz").exists():
        z = np.load("features/features.npz")
        np.savez_compressed(small, X_sum=z["X_sum"], y=z["y"], split=z["split"], sum_names=z["sum_names"])
    if not small.exists():
        return None, None
    z = np.load(small)
    names = [str(n) for n in z["sum_names"]]
    clf = None
    try:
        clf = joblib.load("models/rf.joblib")
        if clf.n_features_in_ != len(names):
            clf = None
    except Exception:
        clf = None
    if clf is None:                       # saved model missing/incompatible: retrain the same model (takes seconds)
        from sklearn.ensemble import RandomForestClassifier
        tr = z["split"] == "train"
        clf = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0, n_jobs=-1)
        clf.fit(np.nan_to_num(z["X_sum"][tr]), z["y"][tr])
    return clf, names


@st.cache_resource
def load_pose(name):
    from ultralytics import YOLO
    return YOLO(name)


def first_frame(path):
    cap = cv2.VideoCapture(str(path))
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    return fps, n, w, h


def to_data_url(frame, max_w=960):
    h, w = frame.shape[:2]
    if w > max_w:
        frame = cv2.resize(frame, (max_w, int(h * max_w / w)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def draw_roi(frame, roi, thick=4):
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (int(roi[0] * w), int(roi[1] * h)), (int(roi[2] * w), int(roi[3] * h)), (255, 150, 0), thick)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def to_h264(src):
    """OpenCV writes mp4v, which browsers cannot play. Re-encode to H.264 if FFmpeg is available."""
    ff = shutil.which("ffmpeg")
    if ff is None:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None
    dst = src.with_name(src.stem + "_h264.mp4")
    try:
        r = subprocess.run([ff, "-y", "-i", str(src), "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-an", str(dst)],
                           capture_output=True)
    except Exception:
        return None
    return dst if r.returncode == 0 and dst.exists() else None


def rally_table(df):
    rows = []
    for rid, g in df.groupby("rally_id"):
        t, n = g.time_sec.to_numpy(), len(g)
        dur = float(t[-1] - t[0]) if n > 1 else 0.0
        rows.append({"rally": int(rid), "strokes": n, "duration_s": round(dur, 2),
                     "tempo_strokes_per_s": round((n - 1) / dur, 2) if dur > 0 else None,
                     "sequence": " > ".join(g.shot_type)})
    return pd.DataFrame(rows)


def transition_fig(df):
    trans = {}
    for _, g in df.groupby("rally_id"):
        s = g.shot_type.tolist()
        for a, b in zip(s[:-1], s[1:]):
            trans[(a, b)] = trans.get((a, b), 0) + 1
    labels = sorted({x for pair in trans for x in pair})
    if not labels:
        return None
    M = np.zeros((len(labels), len(labels)))
    for (a, b), c in trans.items():
        M[labels.index(a), labels.index(b)] = c
    Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(M[i, j]), ha="center", va="center", color="white" if Mn[i, j] > 0.5 else "black")
    ax.set_xlabel("next shot")
    ax.set_ylabel("current shot")
    fig.tight_layout()
    return fig


def speed_fig(res):
    t = np.arange(len(res["speed"])) / res["fps"]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.plot(t, res["speed"], lw=1)
    ax.axhline(res["thr"], color="r", ls="--", lw=0.8, label=f"threshold {res['thr']:.2f}")
    ax.scatter(res["df"].time_sec, res["df"].peak_wrist_speed, color="orange", zorder=3, label="detected strokes")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("wrist speed (torso/s)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


@st.dialog("Select the player's court area", width="large")
def pick_area_dialog(frame, name):
    st.caption("Drag with the mouse around the player's court area: include the player's feet and leave out the "
               "umpire, line judges, the far player and any logo.")
    val = _picker(image=to_data_url(frame), roi=st.session_state.get("roi"), max_height=400,
                  key=f"picker_{name}", default=None)
    drawn = val["roi"] if isinstance(val, dict) and "roi" in val else None
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("✔ Use this area", type="primary", disabled=drawn is None):
        st.session_state["roi"] = tuple(drawn)
        st.rerun()
    if c2.button("Cancel"):
        st.rerun()


def analyze(demo, video_path, roi, pose_name, clf, names, min_speed, min_conf, rally_gap, max_seconds, bar, status):
    try:
        test_kp = os.environ.get("BADMINTON_TEST_KP")       # testing hook only
        if test_kp:
            z = np.load(test_kp)
            kp, fps = z["kp"], float(z["fps"])
            _, _, W, H = video_info(video_path)
        else:
            fps0 = video_info(video_path)[0]
            status.info("Step 1/3: finding and tracking the player (slowest step)...")
            kp, fps, W, H, roi = demo.track_player(
                video_path, load_pose(pose_name), roi, pick=False,
                progress=lambda p: bar.progress(min(0.65 * p, 0.65)), max_frames=int(max_seconds * fps0))
        status.info("Step 2/3: detecting swings and classifying shots...")
        bar.progress(0.68)
        peaks, speed, thr = demo.detect_strokes(kp, fps, min_speed)
        df, events = demo.classify_strokes(kp, fps, peaks, speed, clf, names, min_conf, rally_gap)
        if df is None:
            return None, "No strokes were classified. Try a lower swing threshold or a different court area."
        status.info("Step 3/3: drawing the annotated video...")
        out = Path("results/annotated_videos") / f"{Path(video_path).stem}_demo.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        demo.render(video_path, out, kp, fps, W, H, roi, events, progress=lambda p: bar.progress(0.7 + 0.28 * p))
        h264 = to_h264(out)
        bar.progress(1.0)
        status.success("Done.")
        csv = Path("results") / f"{Path(video_path).stem}_strokes.csv"
        df.to_csv(csv, index=False)
        return {"df": df, "speed": speed, "thr": thr, "fps": fps, "video": out, "h264": h264, "csv": csv,
                "name": Path(video_path).name}, None
    except SystemExit as e:
        return None, str(e)


# ------------------------------------------------------------------ UI
clf, names = load_classifier()
if clf is None:
    st.error("Trained model not found. Run `python src\\02_features.py` and `python src\\03_train.py` first.")
    st.stop()
demo = load_demo_module()

t_title, t_set = st.columns([6, 1])
t_title.markdown("### 🏸 Badminton Shot Recognition & Rally Analysis")
with t_set.popover("⚙ Settings"):
    min_speed = st.slider("Swing threshold (torso lengths/s)", 0.5, 3.0, 1.2, 0.1,
                          help="Lower = more strokes detected (and more false ones).")
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.35, 0.05,
                         help="Below this, the shot is shown as UNCERTAIN.")
    rally_gap = st.slider("Gap that starts a new rally (s)", 1.0, 10.0, 4.0, 0.5)
    max_seconds = st.slider("Analyze at most (seconds)", 5, 120, 30, 5,
                            help="Keeps the run short, especially on the shared online version.")
    pose_name = st.selectbox("Pose model", ["yolo11n-pose.pt", "yolo11s-pose.pt"],
                             help="'s' is more accurate but slower.")
    st.caption("Classes: " + ", ".join(str(c) for c in clf.classes_))

left, right = st.columns([1, 2.4], gap="medium")
with right:
    bar_slot, status_slot = st.empty(), st.empty()          # progress shows here while analysing

video_path = None
with left:
    up = st.file_uploader("Add a match video", type=["mp4", "mov", "avi", "mkv"])
    samples = sorted(list(Path("samples").glob("*.mp4")) + list(Path("clips").glob("*.mp4")))
    sample = None
    if samples:
        sample = st.selectbox("or use a sample clip", ["—"] + samples,
                              format_func=lambda p: p if isinstance(p, str) else p.name)
    if up is not None:
        Path("uploads").mkdir(exist_ok=True)
        video_path = Path("uploads") / up.name
        video_path.write_bytes(up.getbuffer())
    elif sample not in (None, "—"):
        video_path = sample

    roi = None
    if video_path is not None:
        name = Path(video_path).name
        if st.session_state.get("video_name") != name:          # a new video: reset and ask for the area
            st.session_state.update(video_name=name, roi=None, asked=False)
        frame = first_frame(video_path)
        if frame is None:
            st.error("Could not read this video.")
            st.stop()
        roi = st.session_state.get("roi")
        if roi is None and not st.session_state.get("asked"):
            st.session_state["asked"] = True
            pick_area_dialog(frame, name)                        # pops up automatically
        if roi is not None:
            st.image(draw_roi(frame, roi), width=250)
        else:
            st.caption("Court area not selected yet.")
        b1, b2 = st.columns(2)
        if b1.button("✏ Change area" if roi else "✏ Select area", width="stretch"):
            pick_area_dialog(frame, name)
        go = b2.button("▶ Analyze", type="primary", disabled=roi is None, width="stretch")
        if go:
            bar, status = bar_slot.progress(0.0), status_slot
            res, err = analyze(demo, video_path, roi, pose_name, clf, names, min_speed, min_conf, rally_gap,
                               max_seconds, bar, status)
            if err:
                status.error(err)
                st.session_state.pop("res", None)
            else:
                bar_slot.empty()
                status_slot.empty()
                st.session_state["res"] = res

with right:
    res = st.session_state.get("res")
    if video_path is None:
        st.info("**How to use:** 1) add a video on the left  →  2) drag a box around the player in the pop-up  →  "
                "3) press **Analyze**. Results appear here.")
    elif res is None or res["name"] != Path(video_path).name:
        st.caption("Select the court area, then press **Analyze**.")
    else:
        df = res["df"]
        rt = rally_table(df)
        tempo = rt.tempo_strokes_per_s.dropna()
        m = st.columns(4)
        m[0].metric("Strokes detected", len(df))
        m[1].metric("Rallies", int(df.rally_id.max()))
        m[2].metric("Mean tempo (strokes/s)", f"{tempo.mean():.2f}" if len(tempo) else "n/a")
        m[3].metric("Uncertain strokes", int((df.confidence < min_conf).sum()))
        t0, t1, t2, t3, t4 = st.tabs(["🎥 Video", "Strokes", "Rallies", "Transitions", "Swing detection"])
        with t0:
            a, b = st.columns([3, 2])
            with a:
                if res["h264"] is not None:
                    st.video(res["h264"].read_bytes())
                else:
                    st.warning("FFmpeg not found: the video cannot play in the browser. Download it instead.")
                    st.download_button("Download annotated video", res["video"].read_bytes(),
                                       file_name=res["video"].name)
            with b:
                st.caption("Shots detected")
                st.bar_chart(df.shot_type.value_counts(), height=180)
                st.download_button("⬇ Strokes CSV", df.to_csv(index=False), file_name=res["csv"].name,
                                   mime="text/csv")
        with t1:
            show = df[["stroke_id", "rally_id", "time_sec", "shot_type", "confidence", "peak_wrist_speed"]]
            st.dataframe(show, width="stretch", hide_index=True, height=190)
            sid = st.selectbox("Class probabilities for stroke", df.stroke_id)
            row = df[df.stroke_id == sid].iloc[0]
            st.bar_chart(pd.Series({c[2:]: row[c] for c in df.columns if c.startswith("p_")}), height=110)
        with t2:
            st.dataframe(rt, width="stretch", hide_index=True, height=300)
        with t3:
            fig = transition_fig(df)
            if fig is None:
                st.info("No rally has two or more strokes, so there are no transitions to show.")
            else:
                st.pyplot(fig, width="content")
        with t4:
            st.pyplot(speed_fig(res), width="content")
            st.caption("Orange dots = strokes sent to the classifier. Raise the threshold if non-strokes appear, "
                       "lower it if real swings are missed.")
        st.caption("Prototype: swings are found from wrist-speed peaks (slow shots can be missed); five shot types; "
                   "trained on one dataset's camera view. Use the confidence as a guide.")
