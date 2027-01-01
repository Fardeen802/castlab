"""Local casting-image training; validation uses the separate test folder."""
from pathlib import Path
import random
import threading
import time
from backend.run_metadata import new_run, timestamp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset_casting/casting_data/casting_data'
CLASSES = ['def_front', 'ok_front']
state = {'status': 'idle', 'history': [], 'model': None, 'error': None}
lock = threading.Lock()


models = {}
reports = {}
KINDS = ('ANN', 'CNN', 'ResNet', 'EfficientNet', 'ConvNeXt', 'ViT')


def trained_model(kind):
    with lock:
        return models.get(kind)


def snapshot(kind=None):
    with lock:
        active = state['model'] if state['status'] == 'training' else None
        result = state if kind is None or kind == state['model'] else reports.get(kind)
        if result is None:
            result = dict(model=kind, status='idle', history=[], error=None)
        return {**result, 'history': list(result['history']), 'active_model': active}


def files(split):
    return [[p for p in sorted((DATA / split / name).glob('*')) if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}] for name in CLASSES]


def train(kind):
    try:
        import torch
        from PIL import Image
        import numpy as np
        from torch import nn
        torch.set_num_threads(2)
        with lock:
            if state.get('seed') is None:
                state.update(new_run())
            seed = state['seed']
        torch.manual_seed(seed)
        rng = random.Random(seed)
        groups = files('train')
        if any(len(group) < 500 for group in groups):
            raise ValueError('Need at least 500 training images per class.')
        selected = [(p, label) for label, group in enumerate(groups) for p in rng.sample(group, 500)]
        rng.shuffle(selected)
        validation = [(p, label) for label, group in enumerate(files('test')) for p in group]
        if not validation:
            raise ValueError('No test images found.')
        def tensors(items):
            images = []
            for path, _ in items:
                with Image.open(path) as im:
                    images.append(np.asarray(im.convert('L').resize((64, 64)), dtype=np.float32).copy() / 255.)
            return torch.from_numpy(np.stack(images)).unsqueeze(1), torch.tensor([label for _, label in items])
        x, y = tensors(selected)
        vx, vy = tensors(validation)
        from backend.networks import create_model
        model = create_model(kind)
        transfer = kind in ('EfficientNet', 'ConvNeXt')
        started = time.time()
        if transfer:
            # The frozen backbone always stays in eval mode; cache features once.
            model.eval()
            with torch.no_grad():
                x = torch.cat([model.extract(batch) for batch in x.split(16)])
                vx = torch.cat([model.extract(batch) for batch in vx.split(16)])
            predictor = model.network.classifier
        else:
            predictor = model
        learning_rate = .003 if transfer else .001
        optimizer = torch.optim.Adam((p for p in predictor.parameters() if p.requires_grad), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30) if kind in ('EfficientNet', 'ConvNeXt') else None
        criterion = nn.CrossEntropyLoss()
        for epoch in range(1, 31):
            predictor.train()
            total_loss = correct = 0
            for idx in torch.randperm(len(y)).split(32):
                optimizer.zero_grad()
                logits = predictor(x[idx])
                loss = criterion(logits, y[idx])
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(idx)
                correct += (logits.argmax(1) == y[idx]).sum().item()
            predictor.eval()
            val_correct, val_loss_sum = 0, 0.
            with torch.no_grad():
                for i in range(0, len(vy), 64):
                    val_logits = predictor(vx[i:i+64])
                    val_correct += (val_logits.argmax(1) == vy[i:i+64]).sum().item()
                    val_loss_sum += nn.functional.cross_entropy(val_logits, vy[i:i+64], reduction='sum').item()
            if scheduler is not None:
                scheduler.step()
            with lock:
                state['history'].append({'epoch': epoch, 'loss': round(total_loss / 1000, 4), 'accuracy': round(correct / 1000, 4), 'validation_accuracy': round(val_correct / len(vy), 4), 'validation_loss': round(val_loss_sum / len(vy), 4)})
                state['elapsed_seconds'] = round(time.time() - started, 1)
        model.eval()
        model.zero_grad(set_to_none=True)
        evaluation = dict(model=kind, accuracy=val_correct/len(vy), loss=val_loss_sum/len(vy),
                          images=len(vy), correct=val_correct, evaluated_at=timestamp())
        with lock:
            models[kind] = model
            state.update(status='completed', completed_at=timestamp(), evaluation=evaluation)
            reports[kind] = state.copy()
    except Exception as exc:
        with lock:
            state.update(status='failed', error=str(exc))


def start(kind):
    if kind not in KINDS:
        raise ValueError('Unknown model')
    with lock:
        if state['status'] == 'training':
            return False
        metadata = new_run(state.get('seed'))
        models.pop(kind, None)
        reports.pop(kind, None)
        state.clear()
        state.update(status='training', history=[], model=kind, error=None, elapsed_seconds=0, **metadata)
    threading.Thread(target=train, args=(kind,), daemon=True).start()
    return True
