"""Web service: compare a reference signature with a questioned one."""
import io
import json

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile

from preprocess import load_ink, to_tensor

session = ort.InferenceSession("model/model.onnx", providers=["CPUExecutionProvider"])
with open("model/meta.json") as f:
    THRESHOLD = json.load(f)["threshold"]

app = FastAPI(title="Signature verification")


def read(upload):
    try:
        return to_tensor(load_ink(io.BytesIO(upload.file.read())))[None]
    except (OSError, ValueError) as e:
        raise HTTPException(400, f"{upload.filename}: {e}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(reference: UploadFile = File(...), questioned: UploadFile = File(...)):
    logit = session.run(None, {"a": read(reference), "b": read(questioned)})[0][0]
    score = float(1 / (1 + np.exp(-logit)))
    return {"score": score, "threshold": THRESHOLD,
            "verdict": "match" if score >= THRESHOLD else "possible forgery"}
