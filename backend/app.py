from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Allow the local React frontend to call this backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MODELS_DIR = Path(__file__).resolve().parent / "models"


@app.get("/api/models")
def list_models():
    if not MODELS_DIR.is_dir():
        raise HTTPException(
            status_code=500,
            detail="The backend/models folder was not found.",
        )

    models = []

    for file in sorted(MODELS_DIR.glob("*.py")):
        if not file.is_file() or file.is_symlink():
            continue

        if file.name.startswith("_"):
            continue

        models.append({
            "id": file.stem,
            "name": file.stem.replace("_", " "),
            "filename": file.name,
            "size_bytes": file.stat().st_size,
        })

    return {"models": models}

from backend import training
from pydantic import BaseModel
from typing import Literal

class TrainingRequest(BaseModel):
    model: Literal['ANN', 'CNN', 'ResNet']

@app.get('/api/training')
def training_status(model: Literal['ANN', 'CNN', 'ResNet'] | None = None):
    return training.snapshot(model)

@app.post('/api/training')
def start_training(request: TrainingRequest):
    if not training.start(request.model):
        raise HTTPException(status_code=409, detail='Training is already running.')
    return training.snapshot()

@app.get('/api/dataset')
def dataset_info():
    return {'training_images': 1000, 'epochs': 30, 'image_size': 64,
            'classes': training.CLASSES,
            'available_train': sum(map(len, training.files('train'))),
            'validation_images': sum(map(len, training.files('test')))}


@app.get('/api/gates/{gate}')
def gate_result(gate: Literal['AND', 'OR', 'XOR'], a: int = Query(default=0, ge=0, le=1), b: int = Query(default=0, ge=0, le=1)):
    from backend.models import perceptronAND, perceptronOR, XOR_Multilayer
    history = []
    if gate == 'XOR':
        predict = lambda x, y: XOR_Multilayer.predict(x, y)
        parameters = {'hidden_or': {'weights': [1, 1], 'bias': -0.5},
                      'hidden_nand': {'weights': [-1, -1], 'bias': 1.5},
                      'output_and': {'weights': [1, 1], 'bias': -1.5}}
    else:
        module = perceptronAND if gate == 'AND' else perceptronOR
        weights, bias, history = module.train(return_history=True)
        predict = lambda x, y: module.predict((x, y), weights, bias)
        parameters = {'weights': weights, 'bias': bias}
    return {'gate': gate, 'a': a, 'b': b, 'output': predict(a, b), 'parameters': parameters, 'history': history,
            'truth_table': [{'a': x, 'b': y, 'output': predict(x, y)} for x in (0, 1) for y in (0, 1)]}
