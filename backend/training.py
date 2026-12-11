"""Local casting-image training; validation uses the separate test folder."""
from pathlib import Path
import json
import random
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset_casting/casting_data/casting_data'
CLASSES = ['def_front', 'ok_front']
state = {'status': 'idle', 'history': [], 'model': None, 'error': None}
lock = threading.Lock()


OUTPUT = ROOT / 'backend/checkpoints'
KINDS = ('ANN', 'CNN', 'ResNet', 'EfficientNet', 'ConvNet')


def saved_result(kind):
    path = OUTPUT / f'{kind.lower()}.json'
    if path.exists():
        with path.open() as file:
            return json.load(file)
    return {'status': 'idle', 'history': [], 'model': kind, 'error': None,
            'checkpoint_exists': (OUTPUT / f'{kind.lower()}.pt').exists()}


def snapshot(kind=None):
    with lock:
        active_model = state['model'] if state['status'] == 'training' else None
        if kind is None or state['model'] == kind:
            result = {**state, 'history': list(state['history'])}
        else:
            result = saved_result(kind)
        return {**result, 'active_model': active_model}


def files(split):
    return [[p for p in sorted((DATA / split / name).glob('*')) if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}] for name in CLASSES]


def train(kind):
    try:
        import torch
        from PIL import Image
        import numpy as np
        from torch import nn
        torch.set_num_threads(2)
        torch.manual_seed(42)
        rng = random.Random(42)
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
        transfer = kind == 'EfficientNet'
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
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30) if kind in ('EfficientNet', 'ConvNet') else None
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
            with torch.no_grad():
                val_correct = sum((predictor(vx[i:i+64]).argmax(1) == vy[i:i+64]).sum().item() for i in range(0, len(vy), 64))
            if scheduler is not None:
                scheduler.step()
            with lock:
                state['history'].append({'epoch': epoch, 'loss': round(total_loss / 1000, 4), 'accuracy': round(correct / 1000, 4), 'validation_accuracy': round(val_correct / len(vy), 4)})
                state['elapsed_seconds'] = round(time.time() - started, 1)
        OUTPUT.mkdir(exist_ok=True)
        torch.save({'state_dict': model.state_dict(), 'model': kind, 'classes': CLASSES, 'image_size': 64, 'training_images': 1000, 'epochs': 30, 'pretrained': transfer, 'history': list(state['history'])}, OUTPUT / f'{kind.lower()}.pt')
        with lock:
            state['status'] = 'completed'
            result = {**state, 'history': list(state['history'])}
            temporary = OUTPUT / f'{kind.lower()}.json.tmp'
            temporary.write_text(json.dumps(result, indent=2))
            temporary.replace(OUTPUT / f'{kind.lower()}.json')
    except Exception as exc:
        with lock:
            state.update(status='failed', error=str(exc))


def start(kind):
    if kind not in KINDS:
        raise ValueError('Unknown model')
    with lock:
        if state['status'] == 'training':
            return False
        state.update(status='training', history=[], model=kind, error=None, elapsed_seconds=0)
    threading.Thread(target=train, args=(kind,), daemon=True).start()
    return True
