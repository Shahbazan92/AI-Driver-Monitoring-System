import io, json, math, threading, time, urllib.request, wave
from pathlib import Path

import av, cv2, mediapipe as mp, numpy as np, onnxruntime as ort, streamlit as st
from huggingface_hub import hf_hub_download
from mediapipe.tasks.python import BaseOptions, vision
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from monitor import DANGER, SAFE, WARNING, DriverMonitor

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
COLORS = {SAFE: (60, 180, 75), WARNING: (0, 190, 255), DANGER: (0, 0, 230)}  # BGR


def secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:  # no secrets file
        return ""


@st.cache_resource(show_spinner="Downloading face model...")
def model_path():
    path = Path("/tmp" if Path("/tmp").exists() else ".") / "face_landmarker.task"
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, part)
        part.replace(path)
    return str(path)


@st.cache_data(ttl=600, show_spinner=False)
def relay_servers(token):
    """Free Hugging Face camera relay. Errors are raised, so failures are not cached."""
    req = urllib.request.Request("https://fastrtc-turn-service.hf.space/credentials?ttl=3600",
                                 headers={"Authorization": f"Bearer {token}", "User-Agent": "driver-monitor"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["iceServers"]


def ice_servers():
    if not secret("HF_TOKEN"):
        st.warning("Camera relay is OFF: HF_TOKEN is missing from Secrets. "
                   "This is fine on your own computer, but the cloud app may not connect.")
    else:
        try:
            servers = relay_servers(secret("HF_TOKEN"))
            st.success("Camera relay is ON")
            return servers
        except Exception as e:
            st.error(f"Camera relay failed: {type(e).__name__} {getattr(e, 'code', '')}")
    return [{"urls": ["stun:stun.l.google.com:19302"]}]


@st.cache_resource(show_spinner="Downloading expression model (about 343 MB, first time only)...")
def emotion_model():
    repo = "trpakov/vit-face-expression"
    config = json.loads(Path(hf_hub_download(repo, "onnx/config.json")).read_text())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # leave CPU for the video
    session = ort.InferenceSession(hf_hub_download(repo, "onnx/model.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    return session, [config["id2label"][str(i)].lower() for i in range(len(config["id2label"]))]


def read_emotions(model, face_rgb):
    session, labels = model
    x = cv2.resize(face_rgb, (224, 224)).astype(np.float32) / 127.5 - 1
    logits = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
    prob = np.exp(logits - logits.max())
    return dict(zip(labels, (prob / prob.sum()).tolist()))


@st.cache_data
def siren():
    t = np.linspace(0, 2, 32000, endpoint=False)
    tone = np.where((t * 4).astype(int) % 2, np.sin(2*np.pi*960*t), np.sin(2*np.pi*720*t))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((tone * 28000).astype(np.int16).tobytes())
    return buf.getvalue()


# Runs in the driver's browser: a button to allow notifications
ENABLE_HTML = """<button id="allow">Allow device notifications</button> <span id="perm"></span>
<script>
const out = document.getElementById("perm");
const show = () => out.textContent = "Notification" in window ? Notification.permission : "not supported";
document.getElementById("allow").onclick = () => Notification.requestPermission().then(show);
show();
</script>"""


def notify_device(alert_id):
    st.html(f"""<script>
if (window.lastAlert !== "{alert_id}") {{
  window.lastAlert = "{alert_id}";
  navigator.vibrate?.([500, 200, 500]);
  try {{
    if (Notification.permission === "granted")
      new Notification("Driver alert", {{body: "Stop the car safely and rest.", requireInteraction: true}});
  }} catch (e) {{}}
}}
</script>""", unsafe_allow_javascript=True)


class Processor:
    def __init__(self, model, emotion, sensitivity):
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self.monitor = DriverMonitor(sensitivity)
        self.emotion, self.emotions, self.busy, self.last_read = emotion, None, False, 0.0
        self.state = (SAFE, "calibrating", [])
        self.last_ts, self.last_alert = 0, 0.0

    def _classify(self, face):
        try:
            self.emotions = read_emotions(self.emotion, face)
        finally:
            self.busy = False

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        now = time.monotonic()
        self.last_ts = max(self.last_ts + 1, int(now * 1000))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.last_ts)
        blend, pitch, yaw = None, 0.0, 0.0
        if res.face_blendshapes:
            blend = {c.category_name: c.score for c in res.face_blendshapes[0]}
            R = res.facial_transformation_matrixes[0]
            pitch = math.degrees(math.atan2(R[2][1], R[2][2]))
            yaw = math.degrees(math.asin(max(-1.0, min(1.0, -R[2][0]))))
        if blend is None:
            self.emotions = None
        elif not self.busy and now - self.last_read >= 1:
            h, w = rgb.shape[:2]
            xs = [p.x * w for p in res.face_landmarks[0]]
            ys = [p.y * h for p in res.face_landmarks[0]]
            face = rgb[max(0, int(min(ys))):int(max(ys)), max(0, int(min(xs))):int(max(xs))]
            if face.size:
                self.busy, self.last_read = True, now
                threading.Thread(target=self._classify, args=(face.copy(),), daemon=True).start()
        level, label, reasons = self.state = self.monitor.update(
            now, blend, pitch, yaw, self.emotions)

        if level == DANGER and now - self.last_alert > 60:
            self.last_alert = now
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), COLORS[level], -1)
        cv2.putText(img, f"{level} | {label}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


st.set_page_config(page_title="Driver Monitor", page_icon="🚗")
st.title("Driver monitor")
st.caption("Prototype for learning and demos. It is not a certified safety device and cannot detect alcohol or drugs.")

with st.sidebar:
    sensitivity = st.slider("Expression sensitivity", 0.5, 2.0, 1.0, 0.1)
    st.write("Set this before pressing Start. For the first 5 seconds, look ahead with a relaxed face.")

model, emotion = model_path(), emotion_model()
st.html(ENABLE_HTML, unsafe_allow_javascript=True)
ctx = webrtc_streamer(
    key="driver", mode=WebRtcMode.SENDRECV,
    rtc_configuration={"iceServers": ice_servers()},
    media_stream_constraints={"video": {"width": {"ideal": 480}, "height": {"ideal": 360},
                                      "frameRate": {"ideal": 10, "max": 15}}, "audio": False},
    video_processor_factory=lambda: Processor(model, emotion, sensitivity),
    async_processing=True)


@st.fragment(run_every=1)
def status():
    p = ctx.video_processor
    if not ctx.state.playing or p is None:
        st.info("Press Start and allow the camera.")
        return
    level, label, reasons = p.state
    message = f"{level}: {', '.join(reasons) or 'no risk detected'} (expression: {label})"
    {SAFE: st.success, WARNING: st.warning, DANGER: st.error}[level](message)
    if level == DANGER:
        st.subheader("Stop the car safely and rest")
        st.toast("Driver alert: stop safely and rest", icon="🚨")
        notify_device(p.last_alert)
        st.audio(siren(), format="audio/wav", autoplay=True, loop=True)


status()
