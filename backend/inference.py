"""Predict using this backend session’s trained networks."""
from io import BytesIO
import warnings
from fastapi import HTTPException
from backend import training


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
    model = training.trained_model(kind)
    if model is None:
        raise HTTPException(409, 'Finish training this model in this session before prediction.')
    try:
        with torch.inference_mode():
            probabilities = model(torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)).softmax(1)[0].tolist()
    except Exception as exc:
        raise HTTPException(500, 'The model could not be evaluated. Retrain this model and try again.') from exc
    labels = ['Defective', 'OK']
    winner = max(range(2), key=lambda i: probabilities[i])
    return {'model': kind, 'prediction': labels[winner], 'class_key': training.CLASSES[winner],
            'confidence': probabilities[winner],
            'scores': [{'label': label, 'probability': probability} for label, probability in zip(labels, probabilities)]}
