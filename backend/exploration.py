"""Read-only summaries of the local datasets; no training or data changes."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from io import BytesIO
import csv
import math
import statistics
from fastapi import HTTPException
from backend import training, temperature


def casting():
    counts = []
    samples = []
    from PIL import Image
    for split in ('train', 'test'):
        for label, paths in zip(training.CLASSES, training.files(split)):
            counts.append({'split': split, 'class_key': label, 'label': 'Defective' if label == 'def_front' else 'OK', 'count': len(paths)})
            for index, path in enumerate(paths[:3]):
                try:
                    with Image.open(path) as image:
                        width, height = image.size
                    samples.append({'split': split, 'class_key': label, 'index': index, 'filename': path.name,
                                    'width': width, 'height': height,
                                    'url': f'/api/exploration/image?split={split}&label={label}&index={index}'})
                except OSError:
                    continue
    return {'counts': counts, 'total': sum(row['count'] for row in counts), 'samples': samples,
            'training_sample': 1000, 'per_class': 500,
            'source': 'dataset_casting/casting_data/casting_data',
            'note': 'Counts reflect supported image filenames. Samples show up to three images per class and split; this is not a full image-integrity scan. The test folder is used as validation during model training.'}


def thumbnail(split, label, index):
    from PIL import Image
    paths = training.files(split)[training.CLASSES.index(label)]
    if index >= len(paths):
        raise HTTPException(404, 'Sample image not found.')
    try:
        with Image.open(paths[index]) as image:
            image = image.convert('RGB')
            image.thumbnail((240, 240))
            output = BytesIO()
            image.save(output, format='PNG')
        return output.getvalue()
    except OSError as exc:
        raise HTTPException(400, 'Sample image could not be decoded.') from exc


def temperatures():
    import numpy as np
    with temperature.DATA.open(newline='') as file:
        reader = csv.DictReader(file)
        if not {'Date', 'Temp'}.issubset(reader.fieldnames or []):
            raise ValueError('CSV must contain Date and Temp columns.')
        rows = list(reader)
    valid = []
    invalid_dates = invalid_values = missing_values = 0
    for row in rows:
        if not (row.get('Date') or '').strip() or not (row.get('Temp') or '').strip():
            missing_values += 1
        try:
            date = datetime.strptime(row['Date'], '%d-%m-%Y').date()
        except (ValueError, TypeError):
            invalid_dates += 1
            date = None
        try:
            value = float(row['Temp'])
            if not math.isfinite(value):
                raise ValueError('Nonfinite value')
        except (ValueError, TypeError):
            invalid_values += 1
            value = None
        if date is not None and value is not None:
            valid.append((date, value))
    if not valid:
        raise ValueError('No valid dated temperature readings found.')
    valid.sort(key=lambda pair: pair[0])
    values = [value for _, value in valid]
    date_counts = Counter(date for date, _ in valid)
    dates = sorted(date_counts)
    gaps = [{'start': (a+timedelta(days=1)).isoformat(), 'end': (b-timedelta(days=1)).isoformat(), 'days': (b-a).days-1}
            for a,b in zip(dates,dates[1:]) if (b-a).days > 1]
    months, years, seasonal = defaultdict(list), defaultdict(list), defaultdict(list)
    for date,value in valid:
        months[date.strftime('%Y-%m')].append(value)
        years[str(date.year)].append(value)
        seasonal[date.month].append(value)
    counts, edges = np.histogram(values, bins=12)
    return {'source': temperature.DATA.name, 'rows': len(rows), 'valid_rows': len(valid),
            'start': dates[0].isoformat(), 'end': dates[-1].isoformat(),
            'statistics': {'min': min(values), 'max': max(values), 'mean': statistics.mean(values),
                           'median': statistics.median(values), 'std': statistics.pstdev(values),
                           'q1': float(np.percentile(values,25)), 'q3': float(np.percentile(values,75))},
            'quality': {'missing_fields_rows': missing_values, 'invalid_dates': invalid_dates,
                        'invalid_temperatures': invalid_values, 'duplicate_dates': sum(n-1 for n in date_counts.values()),
                        'missing_days': sum(gap['days'] for gap in gaps), 'gaps': gaps},
            'monthly': [{'date': key, 'mean': statistics.mean(items), 'count': len(items)} for key,items in sorted(months.items())],
            'yearly': [{'label': key, 'value': statistics.mean(items)} for key,items in sorted(years.items())],
            'seasonal': [{'label': datetime(2000,key,1).strftime('%b'), 'value': statistics.mean(items)} for key,items in sorted(seasonal.items())],
            'histogram': [{'label': f'{edges[i]:.1f}–{edges[i+1]:.1f}', 'value': int(count)} for i,count in enumerate(counts)],
            'preview': [{'date': date.isoformat(), 'temperature': value} for date,value in valid],
            'note': 'Statistics use valid dated readings; standard deviation is the population standard deviation. Monthly and yearly values are means, not forecasts. Units come from the CSV. Exploration does not modify the source file.'}
