"""Chronological next-day forecasting with train-only scaling and saved metrics."""
from pathlib import Path
from datetime import datetime, timedelta
import csv
import hashlib
import json
import math
import threading

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'temperatureDATASET.csv'
OUTPUT = ROOT / 'backend/temperature_checkpoints'
KINDS = ('SimpleRNN', 'LSTM', 'GRU')
LOOKBACK = 14
EPOCHS = 30
lock = threading.Lock()
states = {}
active_model = None


def dataset():
    with DATA.open(newline='') as file:
        rows = list(csv.DictReader(file))
    dates = [datetime.strptime(row['Date'], '%d-%m-%Y').date() for row in rows]
    values = [float(row['Temp']) for row in rows]
    if len(values) < 100 or not all(math.isfinite(value) for value in values):
        raise ValueError('Dataset needs at least 100 finite temperature readings.')
    if any(b <= a for a, b in zip(dates, dates[1:])):
        raise ValueError('Dates must be unique and in chronological order.')
    return dates, values, hashlib.sha256(DATA.read_bytes()).hexdigest()


def status(kind):
    with lock:
        result = states.get(kind)
        if result is None:
            path = OUTPUT / f'{kind.lower()}.json'
            result = json.loads(path.read_text()) if path.exists() else {'model': kind, 'status': 'idle', 'history': []}
        result = {**result, 'history': list(result.get('history', [])), 'active_model': active_model}
    dates, values, digest = dataset()
    if result.get('dataset_hash') and result['dataset_hash'] != digest and result['status'] != 'training':
        result = {'model': kind, 'status': 'stale', 'history': [], 'active_model': active_model}
    return {**result, 'dataset': {'filename': DATA.name, 'rows': len(values), 'start': dates[0].isoformat(),
                                'end': dates[-1].isoformat(), 'lookback': LOOKBACK, 'epochs': EPOCHS,
                                'missing_days': sum((b-a).days-1 for a,b in zip(dates,dates[1:]))}}


def train(kind):
    global active_model
    try:
        import copy
        import torch
        import numpy as np
        from backend.models.temperature_models import TemperatureModel
        torch.set_num_threads(2)
        torch.manual_seed(42)
        dates, values, digest = dataset()
        train_end, val_end = int(len(values)*.7), int(len(values)*.85)
        mean, std = float(np.mean(values[:train_end])), float(np.std(values[:train_end]))
        std = max(std, 1e-6)
        targets = [i for i in range(LOOKBACK, len(values)) if (dates[i]-dates[i-LOOKBACK]).days == LOOKBACK]
        def split(indices):
            x = torch.tensor([[(value-mean)/std for value in values[i-LOOKBACK:i]] for i in indices], dtype=torch.float32).unsqueeze(-1)
            y = torch.tensor([(values[i]-mean)/std for i in indices], dtype=torch.float32)
            return x, y
        train_indices = [i for i in targets if i < train_end]
        val_indices = [i for i in targets if train_end <= i < val_end]
        test_indices = [i for i in targets if i >= val_end]
        if not all((train_indices, val_indices, test_indices)):
            raise ValueError('Not enough consecutive daily windows for each chronological split.')
        x, y = split(train_indices)
        vx, vy = split(val_indices)
        tx, ty = split(test_indices)
        model = TemperatureModel(kind)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        best_loss, best_weights, best_epoch = float('inf'), None, 0
        for epoch in range(1, EPOCHS+1):
            model.train()
            loss_sum = 0.
            for batch in torch.randperm(len(y)).split(64):
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(model(x[batch]), y[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                loss_sum += loss.item()*len(batch)
            model.eval()
            with torch.no_grad():
                vp = model(vx)
                val_loss = torch.nn.functional.mse_loss(vp, vy).item()
                val_mae = (vp-vy).abs().mean().item()*std
            if val_loss < best_loss:
                best_loss, best_weights, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
            with lock:
                states[kind]['history'].append({'epoch': epoch, 'loss': loss_sum/len(y)*std**2,
                                                'validation_loss': val_loss*std**2, 'validation_mae': val_mae})
        model.load_state_dict(best_weights)
        model.eval()
        with torch.no_grad():
            predictions = model(tx)*std+mean
            actual = ty*std+mean
            mae = (predictions-actual).abs().mean().item()
            rmse = ((predictions-actual).square().mean().sqrt()).item()
        baseline_mae = sum(abs(values[i]-values[i-1]) for i in test_indices)/len(test_indices)
        report = {'model': kind, 'status': 'completed', 'dataset_hash': digest, 'history': states[kind]['history'],
                  'best_epoch': best_epoch, 'test_mae': mae, 'test_rmse': rmse, 'baseline_mae': baseline_mae,
                  'splits': {'train': len(y), 'validation': len(vy), 'test': len(ty)},
                  'test_predictions': [{'date': dates[i].isoformat(), 'actual': values[i], 'predicted': float(p)}
                                       for i,p in zip(test_indices[-90:],predictions[-90:])]}
        OUTPUT.mkdir(exist_ok=True)
        checkpoint = {'state_dict': best_weights, 'model': kind, 'mean': mean, 'std': std,
                      'lookback': LOOKBACK, 'dataset_hash': digest, 'best_epoch': best_epoch}
        temporary = OUTPUT / f'{kind.lower()}.pt.tmp'
        torch.save(checkpoint, temporary)
        temporary.replace(OUTPUT / f'{kind.lower()}.pt')
        temporary = OUTPUT / f'{kind.lower()}.json.tmp'
        temporary.write_text(json.dumps(report, indent=2))
        temporary.replace(OUTPUT / f'{kind.lower()}.json')
        with lock:
            states[kind] = report
    except Exception as exc:
        with lock:
            states[kind].update(status='failed', error=str(exc))
    finally:
        with lock:
            active_model = None


def start(kind):
    global active_model
    with lock:
        if active_model is not None:
            return False
        active_model = kind
        states[kind] = {'model': kind, 'status': 'training', 'history': []}
    threading.Thread(target=train, args=(kind,), daemon=True).start()
    return True


def forecast(kind):
    import torch
    from backend.models.temperature_models import TemperatureModel
    dates, values, digest = dataset()
    result = status(kind)
    if result['status'] != 'completed':
        raise ValueError('Train this model on the current dataset before predicting.')
    if (dates[-1]-dates[-LOOKBACK]).days != LOOKBACK-1:
        raise ValueError('The latest 14 readings must cover consecutive days.')
    checkpoint = torch.load(OUTPUT / f'{kind.lower()}.pt', map_location='cpu', weights_only=True)
    if checkpoint['dataset_hash'] != digest:
        raise ValueError('Dataset changed. Retrain the model.')
    model = TemperatureModel(kind)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    x = torch.tensor([[(v-checkpoint['mean'])/checkpoint['std'] for v in values[-LOOKBACK:]]], dtype=torch.float32).unsqueeze(-1)
    with torch.no_grad():
        value = model(x).item()*checkpoint['std']+checkpoint['mean']
    return {'model': kind, 'date': (dates[-1]+timedelta(days=1)).isoformat(), 'temperature': value,
            'recent': [{'date': d.isoformat(), 'temperature': v} for d,v in zip(dates[-LOOKBACK:],values[-LOOKBACK:])]}
