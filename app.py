"""Streamlit dashboard. Run:  python -m streamlit run app.py"""
import json
import time

import cv2
import pandas as pd
import streamlit as st

import config
import utils

st.set_page_config(page_title="Facial Expression Detection", page_icon="🎭", layout="wide")

st.markdown("""
<style>
h1 {letter-spacing:-0.02em;}
.cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(105px,1fr)); gap:10px;
        margin:8px 0 18px;}
.card {background:#221E3D; border-radius:14px 14px 4px 4px; padding:14px 12px 0;
       overflow:hidden;}
.card .face {font-size:1.7rem;}
.card .name {font-weight:600;}
.card .score {font-size:1.35rem; font-variant-numeric:tabular-nums; margin-bottom:8px;}
.bar {height:6px; margin:0 -12px; background:#37315C;}
.bar div {height:100%;}
</style>
""", unsafe_allow_html=True)

EMOJI = dict(zip(config.CLASS_NAMES, ["😠", "🤢", "😨", "😄", "😢", "😲", "😐"]))


@st.cache_resource(show_spinner="Loading model...")
def get_model(modified_time):
    """The file time is the cache key, so a retrained model is reloaded."""
    return utils.load_emotion_model()


def show_cards(slot, probs=None):
    html = ""
    for i, name in enumerate(config.CLASS_NAMES):
        value = 0.0 if probs is None else float(probs[i])
        score = "–" if probs is None else f"{value:.0%}"
        html += (f'<div class="card"><div class="face">{EMOJI[name]}</div>'
                 f'<div class="name">{name.title()}</div><div class="score">{score}</div>'
                 f'<div class="bar"><div style="width:{value:.0%};'
                 f'background:{config.COLORS[name]}"></div></div></div>')
    slot.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def show_distribution(slot):
    counts = st.session_state.counts
    if sum(counts.values()) == 0:
        slot.info("No predictions yet. Start the camera to build this chart.")
        return
    table = pd.DataFrame({"Expression": list(counts), "Frames": list(counts.values())})
    slot.bar_chart(table, x="Expression", y="Frames", color="#9D8CFF")


st.session_state.setdefault("counts", {name: 0 for name in config.CLASS_NAMES})

st.title("Real-time facial expression detection")
st.write("A CNN looks at faces from your webcam and predicts the visible facial "
         "expression. A prediction does not confirm what a person actually feels.")

model, detector, problem = None, None, None
try:
    detector = utils.load_face_detector()
    if not config.MODEL_PATH.is_file():
        utils.load_emotion_model()  # raises the "train first" message
    model = get_model(config.MODEL_PATH.stat().st_mtime)
except (FileNotFoundError, RuntimeError) as error:
    problem = str(error)

cards = st.empty()
show_cards(cards)

live, chart = st.columns([3, 2])
with live:
    st.subheader("Webcam detection")
    if problem:
        st.warning(problem)
    index = st.number_input("Camera index", 0, 5, 0)
    running = st.toggle("Start camera", disabled=model is None)
    status = st.empty()
    video = st.empty()
with chart:
    st.subheader("Expression distribution")
    if st.button("Clear chart"):
        st.session_state.counts = {name: 0 for name in config.CLASS_NAMES}
    distribution = st.empty()
    show_distribution(distribution)

how, model_tab, data_tab, perf = st.tabs(
    ["How to use", "Model", "Dataset", "Performance"])
with how:
    st.markdown("""
1. Train the model once with `train.py`, then reload this page.
2. Turn on **Start camera**. Face the camera in even light.
3. The cards show scores for the largest face. Every face gets a box on the video.
4. Turn the camera off when finished. Do not run `webcam.py` at the same time.

The camera used is the one on the computer running this app. Video is not saved.
""")
with model_tab:
    st.write("Three blocks of two convolution layers (32, 64, 128 filters), each with "
             "batch normalization, ReLU, max pooling and dropout, followed by a "
             "256-unit dense layer and a 7-class softmax. Input: 48×48 grayscale.")
    st.write("Confidence is the softmax score for one face. It is not the model's accuracy.")
with data_tab:
    st.write("FER-2013: 48×48 grayscale face images in seven classes, with separate "
             "train and test folders.")
    rows = {}
    for split in ("train", "test"):
        for base in (config.DATASET_DIR, config.DATASET_DIR / "fer2013",
                     config.DATASET_DIR / "archive"):
            if (base / split).is_dir():
                rows[split] = [len(list((base / split / n).glob("*")))
                               for n in config.CLASS_NAMES]
                break
    if rows:
        st.dataframe(pd.DataFrame(rows, index=config.CLASS_NAMES))
    else:
        st.info("Dataset not found. See dataset/README.md for download steps.")
with perf:
    if config.METRICS_PATH.is_file() and config.MODEL_PATH.is_file():
        try:
            metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
            a, b, c = st.columns(3)
            a.metric("Test accuracy", f"{metrics['test_accuracy']:.2%}")
            b.metric("Test loss", f"{metrics['test_loss']:.3f}")
            c.metric("Epochs run", metrics["epochs_run"])
            for name in ("accuracy.png", "loss.png", "confusion_matrix.png"):
                if (config.OUTPUT_DIR / name).is_file():
                    st.image(str(config.OUTPUT_DIR / name))
            st.code((config.OUTPUT_DIR / "classification_report.txt").read_text("utf-8"))
        except (OSError, KeyError, ValueError):
            st.error("The result files are incomplete or damaged. Run train.py again.")
    else:
        st.info("No results yet. They appear after training and testing finish.")

# The live loop is last so the whole page is drawn before it starts.
if running and model is not None:
    camera = None
    try:
        camera = utils.open_camera(int(index))
        last_chart = 0.0
        while True:
            ok, frame = camera.read()
            if not ok:
                status.error("The camera stopped sending frames. Turn it off and on.")
                break
            frame = cv2.flip(frame, 1)
            results = utils.analyze_frame(frame, model, detector)
            video.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results:
                label, confidence, probs = results[0]
                status.success(f"Predicted expression: {label.title()} "
                               f"({confidence:.0%} confidence), faces: {len(results)}")
                show_cards(cards, probs)
                for item in results:
                    st.session_state.counts[item[0]] += 1
            else:
                status.info("No face detected. Move into view and face the camera.")
                show_cards(cards)
            if time.time() - last_chart > 2:
                show_distribution(distribution)
                last_chart = time.time()
            time.sleep(0.03)
    except RuntimeError as error:
        status.error(str(error))
    finally:
        if camera is not None:
            camera.release()
