"""Serve the exported DistilBERT model and analyzer from one origin."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
LABELS = ["AGAINST", "FAVOR", "NONE"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.environ.get("MODEL_DIR", str(ROOT / "model")))
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if [config["id2label"][str(i)] for i in range(3)] != LABELS:
        raise ValueError("Unexpected model label mapping")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_dir / "model.onnx"), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    app.state.tokenizer = tokenizer
    app.state.session = session
    app.state.model_name = "Multilingual DistilBERT · ONNX"
    yield


app = FastAPI(title="Indic Climate Stance", lifespan=lifespan)


class Statement(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.get("/api/health")
def health():
    return {"status": "ready", "model": app.state.model_name}


@app.post("/api/predict")
def predict(statement: Statement):
    text = statement.text.strip()
    if not text:
        raise HTTPException(422, "Enter a statement first.")
    encoding = app.state.tokenizer.encode(text)
    logits = app.state.session.run(
        ["logits"],
        {"input_ids": np.asarray([encoding.ids], dtype=np.int64),
         "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64)},
    )[0][0]
    weights = np.exp(logits - np.max(logits))
    scores = weights / weights.sum()
    return {"scores": [{"label": label, "score": float(score)}
                       for label, score in zip(LABELS, scores, strict=True)]}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
