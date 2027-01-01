from typing import Literal
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Lock, Thread

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/news")
root = Path(__file__).resolve().parents[1]
data = root / "data/news"
lock = Lock()
report = {"running": False, "error": None}


@router.get("")
def status():
    with lock:
        return report.copy()


def collect(process):
    try:
        with process:
            for line in process.stdout:
                update = json.loads(line)
                with lock:
                    report.update(update)
        if process.returncode:
            raise RuntimeError("BERT training failed. Check the backend terminal.")
    except Exception as exc:
        with lock:
            report["error"] = str(exc)
    finally:
        with lock:
            report["running"] = False


@router.post("", status_code=202)
def train():
    with lock:
        if report["running"]:
            raise HTTPException(409, "Training is already running.")
        if not (data / "news_summary.csv").exists():
            raise HTTPException(400, "Place news_summary.csv in data/news first.")
        python = root.parent / "DeepLearning/.venv/bin/python"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        if (data / "teacher").is_dir():
            env["NER_TEACHER"] = str(data / "teacher")
        if (data / "base").is_dir():
            env["NER_BASE"] = str(data / "base")
        process = subprocess.Popen(
            [os.getenv("NER_PYTHON", str(python) if python.exists() else sys.executable),
             str(root / "backend/news_ner.py")], env=env, stdout=subprocess.PIPE, text=True)
        report.clear()
        report.update(running=True, error=None)
        Thread(target=collect, args=(process,), daemon=True).start()
        return {"running": True}


from pydantic import BaseModel, Field


class NewsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=30000)
    mode: Literal["summary", "headline", "train"]


@router.get("/gpt2")
def news_examples():
    import csv
    try:
        with (data / "news_summary.csv").open(encoding="latin1", newline="") as source:
            rows = list(csv.DictReader(source))
    except OSError as exc:
        raise HTTPException(404, "News Summary CSV unavailable.") from exc
    valid = [r for r in rows if r['ctext'].strip() and r['headlines'].strip()]
    return {"trained": ranker is not None, "total": len(rows), "usable": len(valid),
            "examples": [{"headline": r["headlines"], "article": " ".join(r["ctext"].split())}
                         for r in valid[:24]]}


from time import monotonic

prediction_lock = Lock()
summary_lock = Lock()
ranker = None
summary_report = dict(status="idle", history=[], elapsed=0)


@router.get("/gpt2/training")
def training_status():
    with summary_lock:
        result = dict(summary_report, history=list(summary_report["history"]))
        if result["status"] == "training":
            result["elapsed"] = round(monotonic()-result["started"], 1)
        return result


def fit_ranker(command, env):
    global ranker
    weights = None
    try:
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env=env) as process:
            for line in process.stdout:
                event = json.loads(line)
                with summary_lock:
                    if "weights" in event:
                        weights = event["weights"]
                    elif "metrics" in event:
                        summary_report["history"].append(event["metrics"])
                    else:
                        summary_report.update(event)
        if process.returncode or weights is None:
            raise RuntimeError("Sentence training failed. Check the backend terminal.")
        with summary_lock:
            ranker = weights
            summary_report.update(status="completed", elapsed=round(monotonic()-summary_report["started"],1))
    except Exception as exc:
        with summary_lock:
            summary_report.update(status="failed", error=str(exc))


@router.post("/gpt2")
def news_prediction(request: NewsRequest):
    global ranker
    if request.mode != "train" and len(request.text.split()) < 5:
        raise HTTPException(400, "Enter at least five words.")
    python = root.parent / "DeepLearning/.venv/bin/python"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    if not prediction_lock.acquire(blocking=False):
        raise HTTPException(409, "GPT-2 is busy. Try again when the current request finishes.")
    try:
        if request.mode == "train":
            with summary_lock:
                if summary_report["status"] == "training":
                    raise HTTPException(409, "Training is already running.")
                ranker = None
                summary_report.clear()
                summary_report.update(status="training", history=[], started=monotonic())
                command = [os.getenv("NER_PYTHON", str(python) if python.exists() else sys.executable),
                           str(root / "backend/gpt_news.py"), "train"]
                Thread(target=fit_ranker, args=(command, env), daemon=True).start()
            return {"status": "training"}
        if ranker is None:
            raise HTTPException(409, "Train the sentence ranker first.")
        result = subprocess.run(
            [os.getenv("NER_PYTHON", str(python) if python.exists() else sys.executable),
             str(root / "backend/gpt_news.py"), request.mode],
            input=json.dumps({"text": request.text, "weights": ranker}),
            text=True, capture_output=True, env=env, timeout=600)
        if result.returncode:
            raise HTTPException(500, result.stderr.strip().splitlines()[-1] if result.stderr else "GPT-2 failed.")
        output = json.loads(result.stdout)
        return {"text": output}
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(503, "GPT-2 worker unavailable or timed out.") from exc
    finally:
        prediction_lock.release()
