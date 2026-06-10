"""多模态情绪识别实测工具（全模型同时评测版）

Usage:
    conda activate lq_fptan
    pip install websockets
    python scripts/demo_test_app.py

浏览器打开: http://localhost:8766
局域网访问: http://<本机IP>:8766
"""
import asyncio
import base64
import json
import ssl
import sys
import threading
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import cv2
import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Adjacency matrix builder
# ============================================================

def build_adjacency_matrix(num_joints, edges):
    a_self = np.eye(num_joints, dtype=np.float32)
    a_neigh = np.zeros((num_joints, num_joints), dtype=np.float32)
    if edges is not None:
        for edge in edges:
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                i, j = int(edge[0]), int(edge[1])
                if 0 <= i < num_joints and 0 <= j < num_joints:
                    a_neigh[i][j] = 1.0
                    a_neigh[j][i] = 1.0
    deg = np.sum(a_neigh, axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    a_neigh_norm = a_neigh / deg
    return np.stack([a_self, a_neigh_norm, a_neigh], axis=0)


# ============================================================
# Face models
# ============================================================

_face_models = {}


def load_all_face_models():
    """Load all face models at startup."""
    import shutil, tempfile

    # Detector
    tmp_dir = Path(tempfile.mkdtemp(prefix="face_det_"))
    shutil.copy2(PROJECT_ROOT / "src" / "face" / "deploy.prototxt", tmp_dir / "deploy.prototxt")
    shutil.copy2(PROJECT_ROOT / "src" / "face" / "res10_300x300_ssd_iter_140000.caffemodel", tmp_dir / "res10.caffemodel")
    detector = cv2.dnn.readNetFromCaffe(str(tmp_dir / "deploy.prototxt"), str(tmp_dir / "res10.caffemodel"))

    # ONNX fer_resnet18
    import onnxruntime as ort
    session = ort.InferenceSession(
        str(PROJECT_ROOT / "src" / "face" / "fer_resnet18.onnx"),
        providers=["CPUExecutionProvider"]
    )
    _face_models["onnx_fer_resnet18"] = {
        "detector": detector,
        "session": session,
        "input": session.get_inputs()[0].name,
        "output": session.get_outputs()[0].name,
        "labels": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
    }

    # HSEmotion B0
    import torch
    _orig = torch.load
    def _patched(*a, **kw):
        kw.setdefault("weights_only", False)
        kw.setdefault("map_location", torch.device("cpu"))
        return _orig(*a, **kw)
    torch.load = _patched
    from hsemotion.facial_emotions import HSEmotionRecognizer
    rec = HSEmotionRecognizer("enet_b0_8_best_afew", device="cpu")
    _face_models["hsemotion_b0"] = {
        "detector": detector,
        "recognizer": rec,
        "labels_map": {
            "anger": "angry", "happiness": "happy", "sadness": "sad",
            "surprise": "surprise", "disgust": "disgust", "fear": "fear",
            "neutral": "neutral", "contempt": "neutral",
        },
    }

    print(f"[FACE] Loaded {len(_face_models)} models")


def detect_face(detector, frame):
    """Detect face in frame, return (x1,y1,x2,y2) or None."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    detector.setInput(blob)
    det = detector.forward()
    best, best_conf = None, 0
    for i in range(det.shape[2]):
        c = det[0, 0, i, 2]
        if c > 0.3 and c > best_conf:
            best = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
            best_conf = c
    return best


def predict_face_all(frame):
    """Run all face models on frame, return {model: {label, conf, probs}}."""
    results = {}
    detector = _face_models.get("onnx_fer_resnet18", {}).get("detector")
    if detector is None:
        return results

    face_box = detect_face(detector, frame)
    if face_box is None:
        return {"no_face": {"label": "no_face", "conf": 0, "probs": {}}}

    x1, y1, x2, y2 = face_box
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return {"no_face": {"label": "no_face", "conf": 0, "probs": {}}}

    # ONNX fer_resnet18
    m = _face_models.get("onnx_fer_resnet18")
    if m:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        f = cv2.resize(gray, (48, 48)).astype(np.float32) / 255.0
        f = (f - 0.5) / 0.5
        f = f.reshape(1, 1, 48, 48)
        logits = m["session"].run([m["output"]], {m["input"]: f})[0][0]
        probs = np.exp(logits - max(logits))
        probs /= probs.sum()
        idx = int(np.argmax(probs))
        results["onnx_fer_resnet18"] = {
            "label": m["labels"][idx],
            "conf": float(probs[idx]),
            "probs": {l: round(float(p), 4) for l, p in zip(m["labels"], probs)},
        }

    # HSEmotion B0
    m = _face_models.get("hsemotion_b0")
    if m:
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        pred_label, _ = m["recognizer"].predict_emotions(rgb, logits=True)
        label = m["labels_map"].get(pred_label.lower(), pred_label.lower())
        all_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        results["hsemotion_b0"] = {
            "label": label,
            "conf": 1.0,
            "probs": {l: (1.0 if l == label else 0.0) for l in all_labels},
        }

    return results


# ============================================================
# Pose models
# ============================================================

_pose_models = {}
_pose_buffer = []


def load_all_pose_models():
    """Load all pose models at startup."""
    import torch
    ckpt_dir = PROJECT_ROOT / "experiments" / "pose" / "benchmark"
    ckpt_map = {
        "stgcn": "emotiontalk_stgcn/best_model.pt",
        "bilstm": "emotiontalk_bilstm/best_model.pt",
        "agcn": "emotiontalk_agcn/best_model.pt",
        "ctrgcn": "emotiontalk_ctrgcn/best_model.pt",
    }

    for name, rel in ckpt_map.items():
        p = ckpt_dir / rel
        if not p.exists():
            print(f"[POSE] {name}: checkpoint not found, skipping")
            continue

        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        if "model_state" in ckpt:
            sd = ckpt["model_state"]
        elif "state_dict" in ckpt:
            sd = ckpt["state_dict"]
        else:
            sd = ckpt
        l2i = ckpt.get("label2id", {"ang": 0, "sad": 1, "neu": 2, "hap": 3})
        i2l = {v: k for k, v in l2i.items()}
        num_joints = ckpt.get("num_joints", 33)
        in_channels = ckpt.get("in_channels", 4)
        dropout = ckpt.get("dropout", 0.5)
        edges = ckpt.get("edges")
        clean = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}

        try:
            if name == "stgcn":
                from src.pose.models.train_stgcn import STGCNEmotion
                adj = torch.from_numpy(build_adjacency_matrix(num_joints, edges)[:2]).float()
                m = STGCNEmotion(in_channels=in_channels, num_classes=len(l2i), dropout=dropout, num_joints=num_joints, adjacency=adj)
            elif name == "bilstm":
                from src.pose.models.train_bilstm import BiLSTMEmotion
                m = BiLSTMEmotion(input_dim=num_joints * in_channels, hidden_dim=96, num_layers=2, num_classes=len(l2i), dropout=dropout)
            elif name == "agcn":
                from src.pose.models.train_agcn import AGCNEmotion
                adj = build_adjacency_matrix(num_joints, edges)
                m = AGCNEmotion(in_channels=in_channels, num_classes=len(l2i), num_joints=num_joints, adjacency=adj)
            elif name == "ctrgcn":
                from src.pose.models.train_ctrgcn import CTRGCNEmotion
                adj = build_adjacency_matrix(num_joints, edges)
                m = CTRGCNEmotion(in_channels=in_channels, num_classes=len(l2i), num_joints=num_joints, adjacency=adj)
            else:
                continue

            m.load_state_dict(clean, strict=False)
            m.eval()
            _pose_models[name] = {"model": m, "i2l": i2l, "num_joints": num_joints, "in_channels": in_channels}
            print(f"[POSE] {name}: loaded")
        except Exception as e:
            print(f"[POSE] {name}: error - {e}")

    print(f"[POSE] Loaded {len(_pose_models)} models")


def predict_pose_all(frame):
    """Run all pose models on frame, return {model: {label, conf, probs}}."""
    global _pose_buffer
    import torch
    import mediapipe as mp

    mp_pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = mp_pose.process(rgb)
    kp = np.zeros((33, 4), dtype=np.float32)
    if result.pose_landmarks:
        for i, lm in enumerate(result.pose_landmarks.landmark):
            kp[i] = [lm.x, lm.y, lm.z, lm.visibility]
        mp.solutions.drawing_utils.draw_landmarks(
            frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
    mp_pose.close()

    _pose_buffer.append(kp)
    if len(_pose_buffer) > 256:
        _pose_buffer[:] = _pose_buffer[-256:]

    if len(_pose_buffer) < 16:
        return {}

    seq = np.stack(_pose_buffer[-256:])
    results = {}

    for name, info in _pose_models.items():
        model = info["model"]
        i2l = info["i2l"]
        num_joints = info["num_joints"]
        try:
            with torch.no_grad():
                x = torch.from_numpy(seq).float()
                if name == "bilstm":
                    x = x.unsqueeze(0).view(1, -1, num_joints * 4)
                elif name in ("agcn", "ctrgcn"):
                    x = x.unsqueeze(0).permute(0, 3, 1, 2).unsqueeze(-1)
                else:
                    x = x.unsqueeze(0).permute(0, 3, 1, 2)
                logits = model(x)
                pa = torch.softmax(logits, dim=1).numpy()[0]
                idx = int(np.argmax(pa))
                label = i2l.get(idx, str(idx))
                conf = float(pa[idx])
                probs = {i2l.get(i, str(i)): round(float(p), 4) for i, p in enumerate(pa)}
                results[name] = {"label": label, "conf": conf, "probs": probs}
        except Exception as e:
            results[name] = {"label": f"error", "conf": 0, "probs": {}}

    return results


# ============================================================
# Text models
# ============================================================

_text_pipelines = {}


def load_all_text_models():
    """Load all text models at startup."""
    from transformers import pipeline

    models = {
        "Chinese-Emotion": "Johnson8187/Chinese-Emotion",
        "Erlangshen-110M": "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment",
    }
    for name, model_id in models.items():
        try:
            _text_pipelines[name] = pipeline("text-classification", model=model_id, top_k=None)
            print(f"[TEXT] {name}: loaded")
        except Exception as e:
            print(f"[TEXT] {name}: error - {e}")

    print(f"[TEXT] Loaded {len(_text_pipelines)} models")


def predict_text_all(text):
    """Run all text models on text, return {model: {label, conf, probs}}."""
    results = {}
    for name, p in _text_pipelines.items():
        try:
            out = p(text)
            if isinstance(out, list) and isinstance(out[0], list):
                out = out[0]
            best = max(out, key=lambda x: x["score"])
            probs = {r["label"]: round(r["score"], 4) for r in out}
            results[name] = {"label": best["label"], "conf": float(best["score"]), "probs": probs}
        except Exception as e:
            results[name] = {"label": f"error", "conf": 0, "probs": {}}
    return results


# ============================================================
# Audio models
# ============================================================

_audio_models = {}


def load_all_audio_models():
    """Load all audio models at startup."""
    try:
        from funasr import AutoModel
        for name in ["emotion2vec_plus_base", "emotion2vec_plus_large"]:
            try:
                _audio_models[name] = AutoModel(model=f"iic/{name}", trust_remote_code=True)
                print(f"[AUDIO] {name}: loaded")
            except Exception as e:
                print(f"[AUDIO] {name}: error - {e}")
    except ImportError:
        print("[AUDIO] funasr not installed, audio models skipped")

    print(f"[AUDIO] Loaded {len(_audio_models)} models")


def predict_audio_all(audio_path):
    """Run all audio models on audio, return {model: {label, conf, probs}}."""
    results = {}
    for name, model in _audio_models.items():
        try:
            out = model.generate(input=audio_path, batch_size_s=300)
            if out and len(out) > 0:
                text = out[0].get("text", str(out[0]))
                results[name] = {"label": text, "conf": 1.0, "probs": {}}
            else:
                results[name] = {"label": "no result", "conf": 0, "probs": {}}
        except Exception as e:
            results[name] = {"label": f"error", "conf": 0, "probs": {}}
    return results


# ============================================================
# HTML
# ============================================================

HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>多模态情绪识别实测</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui;background:#0f172a;color:#e2e8f0;display:flex;flex-direction:column;align-items:center;min-height:100vh;padding:20px}
h1{color:#38bdf8;margin-bottom:16px;font-size:1.4em}
.tabs{display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap;justify-content:center}
.tab{padding:8px 20px;background:#1e293b;border:1px solid #334155;border-radius:8px;cursor:pointer;color:#94a3b8;font-size:14px;transition:.2s}
.tab.active{background:#0f3460;color:#38bdf8;border-color:#38bdf8}
.main{display:flex;gap:16px;flex-wrap:wrap;justify-content:center}
.video-box video{width:640px;height:480px;border-radius:8px;border:2px solid #1e293b;background:#000}
canvas{display:none}
.results{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;max-width:900px}
.card{background:#1e293b;padding:16px;border-radius:8px;border:1px solid #334155}
.card-title{font-size:14px;font-weight:700;color:#38bdf8;margin-bottom:8px}
.card-label{font-size:22px;font-weight:700;margin-bottom:8px}
.bar-row{display:flex;align-items:center;margin:3px 0}
.bar-name{width:60px;font-size:11px;color:#94a3b8}
.bar-track{flex:1;height:14px;background:#0f172a;border-radius:3px;overflow:hidden}
.bar-fill{height:100%;border-radius:3px;transition:width .2s}
.bar-val{width:44px;text-align:right;font-size:10px;color:#64748b;margin-left:4px}
.status{text-align:center;color:#475569;font-size:11px;margin-top:12px}
textarea{width:100%;height:60px;background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:8px;font-size:13px;resize:vertical}
.btn{padding:8px 20px;background:#0f3460;color:#38bdf8;border:1px solid #38bdf8;border-radius:6px;cursor:pointer;font-size:13px;margin:8px 4px}
.btn:hover{background:#1e40af}
.hidden{display:none}
input[type=file]{color:#94a3b8;font-size:12px}
</style></head><body>
<h1>多模态情绪识别实测</h1>
<div class="tabs">
  <div class="tab active" onclick="switchTab('face',this)">Face 面部</div>
  <div class="tab" onclick="switchTab('pose',this)">Pose 姿态</div>
  <div class="tab" onclick="switchTab('text',this)">Text 文本</div>
  <div class="tab" onclick="switchTab('audio',this)">Audio 语音</div>
</div>
<div class="main">
  <div>
    <div class="video-box" id="videoBox"><video id="v" autoplay playsinline muted></video><canvas id="c" width="640" height="480"></canvas></div>
    <div id="textBox" class="hidden" style="width:640px">
      <textarea id="txt" placeholder="输入中文文本..."></textarea>
      <button class="btn" onclick="sendText()">识别</button>
    </div>
    <div id="audioBox" class="hidden" style="width:640px">
      <input type="file" id="audioFile" accept="audio/*" style="width:100%;margin:8px 0">
      <button class="btn" onclick="sendAudio()">识别</button>
    </div>
  </div>
  <div class="results" id="results"></div>
</div>
<div class="status" id="st">连接中...</div>
<script>
let ws,currentTab='face',busy=false;
function switchTab(t,el){
  currentTab=t;document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));el.classList.add('active');
  document.getElementById('videoBox').classList.toggle('hidden',t==='text'||t==='audio');
  document.getElementById('textBox').classList.toggle('hidden',t!=='text');
  document.getElementById('audioBox').classList.toggle('hidden',t!=='audio');
  document.getElementById('results').innerHTML='';
}
async function cam(){
  const v=document.getElementById('v');
  v.srcObject=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false});
}
function send(){
  if(!ws||ws.readyState!==1||busy)return;
  if(currentTab==='text'||currentTab==='audio')return;
  const v=document.getElementById('v'),c=document.getElementById('c'),ctx=c.getContext('2d');
  ctx.drawImage(v,0,0,640,480);
  ws.send(JSON.stringify({image:c.toDataURL('image/jpeg',0.5),mode:currentTab}));
  busy=true;
}
function sendText(){
  if(!ws||ws.readyState!==1)return;
  const txt=document.getElementById('txt').value.trim();
  if(!txt)return;
  ws.send(JSON.stringify({mode:'text',text:txt}));
}
function sendAudio(){
  if(!ws||ws.readyState!==1)return;
  const f=document.getElementById('audioFile').files[0];
  if(!f)return;
  const reader=new FileReader();
  reader.onload=()=>ws.send(JSON.stringify({mode:'audio',audio:reader.result}));
  reader.readAsDataURL(f);
}
function showResults(d){
  const r=document.getElementById('results');r.innerHTML='';
  if(!d.results)return;
  Object.entries(d.results).forEach(([name,data])=>{
    const card=document.createElement('div');card.className='card';
    card.innerHTML=`<div class="card-title">${name}</div><div class="card-label">${data.label} (${data.conf.toFixed(3)})</div>`;
    if(data.probs&&Object.keys(data.probs).length>0){
      Object.entries(data.probs).sort((a,b)=>b[1]-a[1]).forEach(([n,v])=>{
        const p=(v*100).toFixed(1),c=v>.3?'#38bdf8':v>.1?'#1e40af':'#1e293d';
        card.innerHTML+=`<div class="bar-row"><span class="bar-name">${n}</span><div class="bar-track"><div class="bar-fill" style="width:${p}%;background:${c}"></div></div><span class="bar-val">${v.toFixed(3)}</span></div>`;
      });
    }
    r.appendChild(card);
  });
}
function connect(){
  ws=new WebSocket(`wss://${location.hostname}:WS_PORT`);
  ws.onopen=()=>{document.getElementById('st').textContent='已连接';send()};
  ws.onclose=()=>{document.getElementById('st').textContent='断开，重连中...';setTimeout(connect,2000)};
  ws.onmessage=e=>{
    try{showResults(JSON.parse(e.data));}catch(err){}
    busy=false;send();
  };
}
cam();connect();
</script></body></html>"""


# ============================================================
# WebSocket handler
# ============================================================

async def ws_handler(websocket):
    async for msg in websocket:
        try:
            data = json.loads(msg)
            mode = data.get("mode", "face")

            if mode == "face":
                img_b64 = data.get("image", "").split(",")[1]
                frame = cv2.imdecode(np.frombuffer(base64.b64decode(img_b64), np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                results = predict_face_all(frame)

            elif mode == "pose":
                img_b64 = data.get("image", "").split(",")[1]
                frame = cv2.imdecode(np.frombuffer(base64.b64decode(img_b64), np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                results = predict_pose_all(frame)

            elif mode == "text":
                text = data.get("text", "").strip()
                if not text:
                    continue
                results = predict_text_all(text)

            elif mode == "audio":
                audio_b64 = data.get("audio", "").split(",")[1]
                audio_bytes = base64.b64decode(audio_b64)
                import tempfile
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp.write(audio_bytes)
                tmp.close()
                results = predict_audio_all(tmp.name)
                Path(tmp.name).unlink(missing_ok=True)

            else:
                results = {}

            await websocket.send(json.dumps({"results": results}))

        except Exception as e:
            import traceback
            traceback.print_exc()
            await websocket.send(json.dumps({"results": {"error": {"label": str(e), "conf": 0, "probs": {}}}}))


# ============================================================
# Main
# ============================================================

def get_local_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except:
        return "localhost"
    finally:
        s.close()


def main():
    local_ip = get_local_ip()
    ws_port = 8765
    https_port = 8766

    cert_dir = Path(__file__).resolve().parent
    cert_file = str(cert_dir / "cert.pem")
    key_file = str(cert_dir / "cert.key")

    # Load all models
    print("=" * 50)
    print("  Loading models...")
    print("=" * 50)
    load_all_face_models()
    load_all_pose_models()
    load_all_text_models()
    load_all_audio_models()
    print("=" * 50)
    print("  All models loaded!")
    print("=" * 50)

    # HTML
    html = HTML.replace("WS_PORT", str(ws_port)).replace("ws://", "wss://")

    # HTTPS server
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())
        def log_message(self, *a):
            pass

    httpd = HTTPServer(("0.0.0.0", https_port), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert_file, key_file)
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    print(f"  本机访问:   https://localhost:{https_port}")
    print(f"  局域网访问: https://{local_ip}:{https_port}")
    print("  首次访问浏览器会提示\"不安全\"，点击\"高级\"→\"继续访问\"即可")
    print("=" * 50)

    # WSS server
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(cert_file, key_file)

    async def serve_ws():
        async with websockets.serve(ws_handler, "0.0.0.0", ws_port, ssl=ssl_ctx):
            await asyncio.Future()

    asyncio.run(serve_ws())


if __name__ == "__main__":
    main()
