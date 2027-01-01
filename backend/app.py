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
    model: Literal['ANN', 'CNN', 'ResNet', 'EfficientNet', 'ConvNeXt', 'ViT']

@app.get('/api/training')
def training_status(model: Literal['ANN', 'CNN', 'ResNet', 'EfficientNet', 'ConvNeXt', 'ViT'] | None = None):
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
        predict, parameters, history = XOR_Multilayer.train()
    else:
        module = perceptronAND if gate == 'AND' else perceptronOR
        weights, bias, history = module.train(return_history=True)
        predict = lambda x, y: module.predict((x, y), weights, bias)
        parameters = {'weights': weights, 'bias': bias}
    from backend.gate_visuals import visuals
    return {'visuals': visuals(gate, a, b, parameters, predict), 'gate': gate, 'a': a, 'b': b, 'output': predict(a, b), 'parameters': parameters, 'history': history,
            'truth_table': [{'a': x, 'b': y, 'output': predict(x, y)} for x in (0, 1) for y in (0, 1)]}


@app.get('/api/testing/models')
def testing_models():
    return {'models': [{'name': kind, 'trained': training.trained_model(kind) is not None}
                       for kind in training.KINDS]}


from fastapi import Request
from starlette.concurrency import run_in_threadpool

@app.post('/api/predict')
async def predict_image(request: Request, model: Literal['ANN', 'CNN', 'ResNet', 'EfficientNet', 'ConvNeXt', 'ViT']):
    from backend.inference import predict
    content = bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(413, 'Image must be 5 MB or smaller.')
    return await run_in_threadpool(predict, model, bytes(content))


from backend import temperature

class TemperatureRequest(BaseModel):
    model: Literal['SimpleRNN', 'LSTM', 'GRU']

@app.get('/api/temperature')
def temperature_status(model: Literal['SimpleRNN', 'LSTM', 'GRU']):
    try:
        return temperature.status(model)
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(400, f'Cannot read temperatureDATASET.csv: {exc}') from exc

@app.post('/api/temperature/train')
def train_temperature(request: TemperatureRequest):
    if not temperature.start(request.model):
        raise HTTPException(409, 'A temperature model is already training.')
    return temperature.status(request.model)

@app.post('/api/temperature/predict')
def forecast_temperature(request: TemperatureRequest):
    try:
        return temperature.forecast(request.model)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc


from backend import exploration
from fastapi.responses import Response

@app.get('/api/exploration')
def explore_dataset(dataset: Literal['casting', 'temperature']):
    try:
        return exploration.casting() if dataset == 'casting' else exploration.temperatures()
    except (OSError, ValueError) as exc:
        raise HTTPException(400, f'Cannot explore dataset: {exc}') from exc

@app.get('/api/exploration/image')
def exploration_image(split: Literal['train', 'test'], label: Literal['def_front', 'ok_front'], index: int = Query(ge=0, le=2)):
    return Response(exploration.thumbnail(split, label, index), media_type='image/png')


@app.get('/api/metrics')
def model_metrics():
    from backend.metrics import comparison
    return comparison()


from backend.news_api import router as news_router
app.include_router(news_router)

from backend.scratch import router as scratch_router
app.include_router(scratch_router)
