"""Evaluate a model within its live backend process."""
from datetime import datetime, timezone
import hashlib
from backend import training


def signature():
    records = []
    for group in training.files('test'):
        for path in group:
            info = path.stat()
            records.append(f'{path.parent.name}/{path.name}:{info.st_size}:{info.st_mtime_ns}')
    return hashlib.sha256('\n'.join(records).encode()).hexdigest()


def evaluate(kind):
    import numpy as np
    import torch
    from PIL import Image
    model = training.trained_model(kind)
    if model is None:
        raise ValueError('Train this model first.')
    fingerprint = signature()
    examples = [(path,label) for label,group in enumerate(training.files('test')) for path in group]
    if not examples:
        raise ValueError('No test-folder images found.')
    total_loss = 0.
    correct = 0
    with torch.inference_mode():
        for offset in range(0,len(examples),16):
            batch = examples[offset:offset+16]
            pixels = []
            for image_path,_ in batch:
                with Image.open(image_path) as image:
                    pixels.append(np.asarray(image.convert('L').resize((64,64)),dtype=np.float32).copy()/255.)
            inputs = torch.from_numpy(np.stack(pixels)).unsqueeze(1)
            targets = torch.tensor([label for _,label in batch])
            logits = model(inputs)
            total_loss += torch.nn.functional.cross_entropy(logits,targets,reduction='sum').item()
            correct += (logits.argmax(1)==targets).sum().item()
    if model is not training.trained_model(kind) or fingerprint != signature():
        raise ValueError('Model or dataset changed during evaluation. Evaluate again.')
    result = {'model':kind,'accuracy':correct/len(examples),'loss':total_loss/len(examples),
              'images':len(examples),'correct':correct,'source':'casting test folder (also validation)',
              'dataset_signature':fingerprint,
              'evaluated_at':datetime.now(timezone.utc).isoformat()}
    return result
