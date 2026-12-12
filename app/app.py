"""Streamlit app: upload a dermoscopy image and see calibrated probabilities and Grad-CAM maps.

Run with ``streamlit run app/app.py``.
"""

import hashlib
import io

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from matplotlib import colormaps
from PIL import Image

from predictor import (
    CLASS_NAMES, DISCLAIMER, explain_image, fold_probabilities, load_predictor, predict_fold_logits, probabilities,
)

MAX_SIDE = 1600  # larger uploads are shrunk first, the model input is much smaller anyway
CACHE_TTL = 3600  # seconds a cached image / result stays in memory
MONO = '"SF Pro Display", "SF Pro Text", "Helvetica Neue", Helvetica, Arial, sans-serif'

# Flat colours per class: warm for the malignant classes, cool for the benign ones.
CLASS_COLORS = {"mel": "#e5484d", "bcc": "#f76b15", "akiec": "#f5b700",
                "nv": "#3b82f6", "bkl": "#14b8a6", "df": "#8b5cf6", "vasc": "#06b6d4"}

STYLE = """
<style>
html, body, .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button,
.stApp input, .stApp li, .stApp div[data-testid="stMarkdownContainer"], .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stCaptionContainer"], .stApp [data-baseweb="select"] * {font-family: MONO_FONT !important;}
.stApp [data-testid="stIconMaterial"] {font-family: "Material Symbols Rounded" !important;}
.stApp *, .stApp *::before, .stApp *::after {border-radius: 14px !important; box-shadow: none !important;}
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stImage"] button,
.stImage button,
button[aria-label*="fullscreen" i],
button[title*="fullscreen" i],
button[aria-label*="Full screen" i] {display: none !important; visibility: hidden !important; pointer-events: none !important;}
[data-testid="stToolbar"] {display: none;}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(1200px 600px at 10% -12%, #20283a 0%, #141821 42%, #0c0f16 100%);
    color: #f5f7ff;
}
.stApp {color: #f5f7ff;}
.block-container {max-width: 100% !important; padding: 1.2rem 1rem 2rem 1rem;}

.hero {
    text-align: center;
    margin: 0 0 1.4rem 0;
    padding: 1.5rem 1rem 1.1rem 1rem;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    backdrop-filter: blur(6px);
}
.hero h1 {
    font-size: clamp(1.7rem, 3.2vw, 2.35rem);
    font-weight: 650;
    letter-spacing: -0.02em;
    margin: 0;
    padding: 0;
}
.hero p {margin: .42rem 0 0 0; color: #c8d0e0; font-size: .95rem;}

.stApp h4 {
    letter-spacing: -0.01em;
    font-size: 1.06rem;
    margin-bottom: .8rem;
    font-weight: 600;
    color: #f5f7ff;
}

.st-key-left_card, .st-key-right_card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    padding: 1rem 1rem 1.1rem 1rem;
    height: calc(100vh - 320px);
    min-height: calc(100vh - 320px);
    max-height: calc(100vh - 320px);
    display: flex;
    flex-direction: column;
    overflow-y: auto;
}
.st-key-left_card > div, .st-key-right_card > div {height: 100%;}

/* Keep left and right panels visually symmetric. */
[data-testid="column"] {display: flex;}
[data-testid="column"] > div {width: 100%;}
[data-testid="stImage"] button,
[data-testid="StyledFullScreenButton"] {display: none !important;}
[data-testid="stImage"] {display: flex; justify-content: center;}
[data-testid="stImage"] img {border: 1px solid rgba(255, 255, 255, 0.18);}
[data-testid="stImageCaption"] {text-align: center; color: #c5cbdb; font-size: .8rem;}

[data-testid="stFileUploader"] section {
    border: 1px dashed rgba(255, 255, 255, 0.34);
    background: rgba(255,255,255,0.05);
    text-align: center;
}
[data-testid="stFileUploader"] section:hover {background: rgba(255,255,255,0.1); color: #ffffff;}
[data-testid="stFileUploader"] section:hover * {color: #ffffff !important;}
[data-testid="stFileUploaderDropzoneInstructions"] {justify-content: center;}

div.stButton > button {
    border: 1px solid rgba(255, 255, 255, 0.22);
    font-weight: 600;
    background: rgba(255,255,255,0.08);
    color: #f5f7ff;
}
div.stButton > button[kind="primary"] {
    background: #0a84ff;
    color: #fff;
    border-color: #0a84ff;
}
div.stButton > button[kind="primary"]:hover {background: #0363cc; color: #fff;}
div.stButton > button:hover:not([kind="primary"]):not(:disabled) {background: rgba(255,255,255,0.16);}

[data-testid="stMetric"] {
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.18);
    background: rgba(255, 255, 255, 0.08);
    padding: .7rem .45rem;
}
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {justify-content: center;}
[data-testid="stMetricLabel"] {color: #d7dded !important;}
[data-testid="stMetricValue"] {color: #ffffff !important;}
[data-testid="stAlert"] {
    border: 1px solid rgba(255, 255, 255, 0.24);
    background: rgba(255,255,255,0.08);
}
.stApp [data-baseweb="select"] > div {background: rgba(255,255,255,0.08); color: #fff; border: 1px solid rgba(255,255,255,0.2);}
.stApp [data-baseweb="base-input"] > div {background: rgba(255,255,255,0.08); color: #fff; border: 1px solid rgba(255,255,255,0.2);}
.stSlider [data-baseweb="slider"] div[role="slider"] {background: #0a84ff;}
.stSlider [data-testid="stSliderThumbValue"] {color: inherit !important;}


.verdict {
    display: flex;
    align-items: center;
    gap: .9rem;
    padding: .75rem .95rem;
    border: 1px solid rgba(255, 255, 255, 0.16);
    background: rgba(255,255,255,0.07);
    margin-bottom: .95rem;
}
.verdict .tag {font-weight: 700; font-size: 1.25rem; padding: .12rem .72rem; text-transform: uppercase;}
.verdict .name {font-size: 1.05rem; font-weight: 650; letter-spacing: -0.01em;}
.verdict .sub {color: #c3ccde; font-size: .78rem; letter-spacing: .02em;}

.chip {display: inline-block; font-size: .75rem; padding: .08rem .6rem; font-weight: 700; margin: .2rem 0;
       text-transform: uppercase;}
.chips {display: flex; flex-wrap: wrap; gap: .4rem; justify-content: center; margin-top: .3rem;}
.note {
    text-align: center;
    color: #c3cada;
    font-size: .8rem;
    margin-top: 1.55rem;
}

@media (max-width: 980px) {
    .st-key-left_card, .st-key-right_card {
        min-height: auto;
        height: auto;
        max-height: none;
        overflow-y: visible;
    }
    .block-container {padding: 1.2rem .9rem 1.9rem .9rem;}
}
</style>
""".replace("MONO_FONT", MONO)


@st.cache_resource(show_spinner="Loading the models")
def get_predictor():
    """Load the final ensemble once and keep it between reruns."""
    return load_predictor()


@st.cache_resource(show_spinner=False, max_entries=8, ttl=CACHE_TTL)
def _decode(data):
    """Decode and shrink the raw bytes of an upload (cached; the array is only ever read)."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.array(image)


def read_upload(file):
    """RGB uint8 array of an uploaded file, shrunk when very large."""
    return _decode(file.getvalue())


def image_digest(image):
    """Short content hash of an image array, used as the cache key for inference results."""
    return hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=16).hexdigest()


@st.cache_data(show_spinner=False, max_entries=32, ttl=CACHE_TTL)
def cached_fold_logits(_predictor, _image, digest):
    """Per-fold logits of an image (cache key: ``digest``)."""
    return predict_fold_logits(_predictor, _image)


@st.cache_data(show_spinner=False, max_entries=128, ttl=CACHE_TTL)
def cached_explain(_predictor, _image, digest, target, fold):
    """Grad-CAM (picture, map) for one class and fold (cache key: ``digest``, ``target``, ``fold``)."""
    return explain_image(_predictor, _image, target, fold)


def overlay(picture, cam, alpha=0.45):
    """Grad-CAM map (values 0 to 1) blended over the picture, as a uint8 array."""
    heat = (colormaps["jet"](np.clip(cam, 0, 1))[..., :3] * 255).astype(np.float32)
    return ((1 - alpha) * picture.astype(np.float32) + alpha * heat).astype(np.uint8)


def text_on(color):
    """Black or white, whichever reads better on the flat ``color`` (hex string)."""
    red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#000" if 0.299 * red + 0.587 * green + 0.114 * blue > 150 else "#fff"


def card(name):
    """Return a bordered container; the key maps to CSS class ``st-key-<name>``."""
    try:
        return st.container(border=True, key=name)
    except TypeError:  # older Streamlit without container keys
        return st.container(border=True)


def clicked_class(chart_key):
    """Class of the bar clicked in the chart of the previous run, or None."""
    event = st.session_state.get(chart_key)
    points = event["selection"]["points"] if event else []
    return points[0]["x"] if points else None


def probability_figure(result, target):
    """Vertical bar chart of the class probabilities.

    Every class has its own flat colour and a hover label in that colour. The class shown
    in the Grad-CAM map stays fully opaque and the others fade; the predicted class has a
    bold value.
    """
    classes = list(result["probs"])
    values = [result["probs"][c] for c in classes]
    colors = [CLASS_COLORS[c] for c in classes]
    labels = [f"<b>{v:.1%}</b>" if c == result["prediction"] else f"{v:.1%}" for c, v in zip(classes, values)]
    figure = go.Figure(go.Bar(
        x=classes, y=values, marker={"color": colors, "line": {"width": 0}},
        text=labels, textposition="outside", cliponaxis=False,
        textfont={"color": "#f5f7ff", "size": 13},
        customdata=[CLASS_NAMES[c] for c in classes],
        hovertemplate="<b>%{x}</b>  %{customdata}<br>probability %{y:.2%}<extra></extra>",
        hoverlabel={"bgcolor": colors, "font": {"color": [text_on(c) for c in colors], "size": 14},
                    "bordercolor": "rgba(0,0,0,0)"},
        selectedpoints=[classes.index(target)],
        selected={"marker": {"opacity": 1.0}}, unselected={"marker": {"opacity": 0.6}},
    ))
    figure.update_layout(
        yaxis={"range": [0, 1.1], "tickformat": ".0%", "title": None, "gridcolor": "rgba(255,255,255,.2)",
               "tickfont": {"color": "#e6ecfb"}, "zeroline": False},
        xaxis={"title": None, "tickfont": {"size": 14, "color": "#e6ecfb"}},
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        height=400, dragmode=False, clickmode="event+select", bargap=0.2,
        font={"family": MONO, "color": "#f5f7ff"},
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", hovermode="closest",
    )
    return figure


def reset_temperature(value):
    """Button callback: back to the fitted temperature."""
    st.session_state["temperature"] = value


def analyse(predictor, image, uid):
    """Run model inference once and persist outputs in session state."""
    fitted = round(float(predictor["temperature"]), 2)
    digest = image_digest(image)
    fold_logits = cached_fold_logits(predictor, image, digest)
    logits = fold_logits.mean(axis=0, keepdims=True)
    prediction = probabilities(predictor, logits)["prediction"]
    st.session_state.update(uid=uid, predicted=True, logits=logits, fold_logits=fold_logits, temperature=fitted,
                            active_view="avg", digest=digest,
                            cams={(prediction, 0): cached_explain(predictor, image, digest, prediction, 0)})


def legend():
    """Colour legend of the seven classes."""
    html = "".join(f'<span class="chip" style="background:{color};color:{text_on(color)}">{name}</span>'
                   for name, color in CLASS_COLORS.items())
    return f'<div class="chips">{html}</div>'


def show_result(predictor, image, uid):
    """Render result panels: image/Grad-CAM on the left and predictions on the right."""
    classes = list(predictor["classes"])
    fitted = round(float(predictor["temperature"]), 2)
    low, high = predictor["temperature_bounds"]
    logits, cams = st.session_state["logits"], st.session_state["cams"]
    fold_logits = st.session_state["fold_logits"]
    chart_key = f"bars_{uid}"

    temperature_now = st.session_state["temperature"]
    fold_probs = fold_probabilities(predictor, fold_logits, temperature_now)
    active_view = st.session_state.get("active_view", "avg")
    active_fold = None if active_view == "avg" else int(active_view)
    if active_fold is not None and not 0 <= active_fold < len(predictor["models"]):
        active_fold = None
        st.session_state["active_view"] = "avg"

    if active_fold is None:
        display_logits = logits
        view_label = "AVG"
        cam_fold = 0
    else:
        display_logits = fold_logits[active_fold:active_fold + 1]
        view_label = f"FOLD {active_fold}"
        cam_fold = active_fold

    result = probabilities(predictor, display_logits, temperature_now)
    target = clicked_class(chart_key) or result["prediction"]
    if (target, cam_fold) not in cams:
        with st.spinner(f"Computing the Grad-CAM map for {target} (fold {cam_fold})"):
            digest = st.session_state.get("digest") or image_digest(image)
            cams[(target, cam_fold)] = cached_explain(predictor, image, digest, target, cam_fold)
    picture, cam = cams[(target, cam_fold)]

    left, right = st.columns([1, 1], gap="small")
    with left, card("left_card"):
        st.markdown("#### Image and explanation")
        first, second = st.columns(2)
        first.image(image, caption="uploaded image", width="stretch")
        second.image(overlay(picture, cam), caption=f"Grad-CAM for {target} ({view_label}): {CLASS_NAMES[target]}",
                     width="stretch")
        if active_fold is None:
            st.caption("You are viewing the ensemble output (AVG). Grad-CAM uses fold 0 as a representative map. "
                       "Click a class bar on the right to explain another class.")
        else:
            st.caption(f"You are viewing fold {active_fold}. Click a class bar on the right to explain another class.")
        temperature = st.slider(
            "Temperature", float(low), float(high), step=0.01, key="temperature",
            help="Below 1 the probabilities become sharper, above 1 softer. "
                 f"The calibrated value of the final model is {fitted:.2f}.")
        st.button("Use calibrated temperature", on_click=reset_temperature, args=(fitted,),
                  disabled=abs(temperature - fitted) < 1e-9, width="stretch")

    with right, card("right_card"):
        st.caption(f"Selected view: {view_label}")
        selector = st.columns(len(predictor["models"]) + 1)
        avg_active = active_fold is None
        if selector[0].button("AVG\nENSEMBLE", key=f"pick_avg_{uid}", width="stretch",
                              type="primary" if avg_active else "secondary"):
            st.session_state["active_view"] = "avg"
            st.rerun()
        for index in range(len(predictor["models"])):
            vote = classes[int(fold_probs[index].argmax())]
            confidence = float(fold_probs[index].max())
            is_active = active_fold == index
            label = f"FOLD {index}\n{vote} {confidence:.0%}"
            if selector[index + 1].button(label, key=f"pick_fold_{uid}_{index}", width="stretch",
                                           type="primary" if is_active else "secondary"):
                st.session_state["active_view"] = index
                st.rerun()

        prediction = result["prediction"]
        color = CLASS_COLORS[prediction]
        malignant = sum(result["probs"][c] for c in predictor["malignant_classes"])
        st.markdown(
            f'<div class="verdict"><span class="tag" style="background:{color};color:{text_on(color)}">'
            f'{prediction}</span><div><div class="name">{CLASS_NAMES[prediction]}</div>'
            f'<div class="sub">most likely class</div></div></div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("confidence", f"{result['confidence']:.1%}")
        b.metric("malignant combined", f"{malignant:.1%}",
                 help="melanoma + basal cell carcinoma + actinic keratosis / Bowen disease")
        if result["confidence"] < 0.5:
            st.warning("The model is not confident about this image.")
        if active_fold is None:
            votes = [classes[int(row.argmax())] for row in fold_probs]
            agree = sum(v == prediction for v in votes)
            st.markdown(f"**{agree} of {len(votes)} fold models** predict **{prediction}**.")
        else:
            st.markdown(f"Viewing **fold {active_fold}** output only.")
        st.plotly_chart(probability_figure(result, target), key=chart_key, on_select="rerun",
                        selection_mode="points", config={"displayModeBar": False}, width="stretch")
        st.markdown(legend(), unsafe_allow_html=True)
        st.caption("Warm colours are the malignant classes (mel, bcc, akiec), cool colours the benign ones. "
                   "Hover a bar for details, click it to explain that class.")

def main():
    st.set_page_config(page_title="Skin lesion classifier", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>Skin lesion classifier</h1>'
                '<p>Seven-class dermoscopy analysis. Calibrated probabilities. Grad-CAM.</p></div>',
                unsafe_allow_html=True) 

    try:
        predictor = get_predictor()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    if "predicted" not in st.session_state:
        st.session_state["predicted"] = False

    if not st.session_state.get("predicted"):
        _, middle, _ = st.columns([1, 1.6, 1])
        with middle:
            upload = st.file_uploader("Upload a dermoscopy image", type=["jpg", "jpeg", "png"],
                                      label_visibility="collapsed")
            if upload is None:
                st.info("Upload a dermoscopy image (jpg or png) to start.")
            else:
                try:
                    image = read_upload(upload)
                except OSError:
                    st.error("This file could not be read as an image.")
                    st.stop()
                st.session_state["uploaded_image"] = image
                if st.session_state.get("uid") != upload.file_id:
                    st.session_state.update(uid=upload.file_id, predicted=False)
                st.image(image, caption="uploaded image", width=500)
                if st.button("Predict", type="primary", width="stretch"):
                    with st.spinner("Analysing the image with 5 models and 8 views each..."):
                        analyse(predictor, image, upload.file_id)
                    st.rerun()
    else:
        top_left, _ = st.columns([1, 3])
        with top_left:
            if st.button("Analyse another image", width="stretch"):
                st.session_state["predicted"] = False
                st.session_state.pop("uploaded_image", None)
                st.session_state.pop("uid", None)
                st.rerun()
        if st.session_state.get("uploaded_image") is not None and st.session_state.get("uid") is not None:
            show_result(predictor, st.session_state["uploaded_image"], st.session_state["uid"])

    st.markdown(f'<div class="note">{DISCLAIMER}</div>', unsafe_allow_html=True)


main()