"""REST API.  uvicorn api.main:app --host 0.0.0.0 --port 8000"""
import base64, io, logging, os, time
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image

from src.inference import Predictor, load_image

log = logging.getLogger("brain_api")
logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Brain Tumour MRI Decision-Support API", version="1.0")
_pred = None
API_KEY = os.environ.get("API_KEY")  # set in production
MAX_BYTES = 20 * 1024 * 1024


def predictor():
    global _pred
    if _pred is None:
        _pred = Predictor()
    return _pred


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...), x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "invalid API key")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "file too large")
    try:
        rgb = load_image(raw, file.filename or "")
    except Exception as e:
        raise HTTPException(400, f"unreadable image: {e}")
    t0 = time.time()
    res = predictor().predict(rgb)
    cam = Image.fromarray(res.pop("gradcam_overlay"))
    buf = io.BytesIO(); cam.save(buf, format="PNG")
    res["gradcam_png_base64"] = base64.b64encode(buf.getvalue()).decode()
    # audit log: NO image content or patient identifiers are written
    log.info("predict class=%s conf=%.3f review=%s ms=%d", res["prediction"],
             res["confidence"], res["needs_manual_review"], (time.time() - t0) * 1000)
    return res
