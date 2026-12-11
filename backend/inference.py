"""Predict with saved checkpoints and the same preprocessing used in training."""
from functools import lru_cache
from io import BytesIO
import warnings
from fastapi import HTTPException
from backend import training


@lru_cache(maxsize=5)
def load_model(kind, modified, size):
    import torch
    from backend.networks import create_model
    checkpoint = torch.load(training.OUTPUT / f'{kind.lower()}.pt', map_location='cpu', weights_only=True)
    if checkpoint.get('model') != kind or checkpoint.get('classes') != training.CLASSES:
        raise ValueError('Checkpoint model or class metadata does not match.')
    model = create_model(kind, pretrained=False)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    return model


def predict(kind, content):
    import numpy as np
    import torch
    from PIL import Image, UnidentifiedImageError
    if not content:
        raise HTTPException(400, 'Choose an image to upload.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as image:
                if image.format not in ('JPEG', 'PNG', 'WEBP'):
                    raise HTTPException(415, 'Use a JPEG, PNG or WebP image.')
                if image.width * image.height > 20_000_000:
                    raise HTTPException(413, 'Image must contain no more than 20 million pixels.')
                pixels = np.asarray(image.convert('L').resize((64, 64)), dtype=np.float32).copy() / 255.
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(400, 'The uploaded file could not be read as an image.')
    if training.snapshot()['active_model'] == kind:
        raise HTTPException(409, 'This model is training. Wait until training finishes.')
    path = training.OUTPUT / f'{kind.lower()}.pt'
    if not path.is_file():
        raise HTTPException(409, 'Train this model before testing images.')
    try:
        info = path.stat()
        model = load_model(kind, info.st_mtime_ns, info.st_size)
        with torch.inference_mode():
            probabilities = model(torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)).softmax(1)[0].tolist()
    except Exception as exc:
        raise HTTPException(500, 'The saved model could not be loaded or evaluated. Retrain this model and try again.') from exc
    labels = ['Defective', 'OK']
    winner = max(range(2), key=lambda i: probabilities[i])
    return {'model': kind, 'prediction': labels[winner], 'class_key': training.CLASSES[winner],
            'confidence': probabilities[winner],
            'scores': [{'label': label, 'probability': probability} for label, probability in zip(labels, probabilities)]}
