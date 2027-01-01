"""Compare recorded runs without retraining or inventing evaluation metrics."""
from backend import training, temperature

IMAGE_DETAILS = {
    'ViT': ('Vision Transformer', 'From scratch'),
    'ANN': ('Dense neural network', 'From scratch'),
    'CNN': ('Small convolutional network', 'From scratch'),
    'ResNet': ('Custom residual network', 'From scratch'),
    'EfficientNet': ('EfficientNet', '; classifier'),
    'ConvNeXt': ('ConvNeXt', '; classifier'),
}


def comparison():
    available = sum(map(len, training.files('train')))
    validation_count = sum(map(len, training.files('test')))
    image_models = []
    for kind in training.KINDS:
        report = training.snapshot(kind)
        history = report.get('history', [])
        last = history[-1] if history else {}
        accuracy = last.get('accuracy')
        validation = last.get('validation_accuracy')
        architecture, strategy = IMAGE_DETAILS[kind]
        image_models.append({'model': kind, 'architecture': architecture, 'strategy': strategy,
                             'status': report['status'], 'epochs_completed': len(history), 'epochs_total': 30,
                             'training_images': 1000, 'training_per_class': 500,
                             'available_training_images': available, 'validation_images': validation_count,
                             'train_accuracy': accuracy, 'validation_accuracy': validation,
                             'train_error_rate': None if accuracy is None else 1-accuracy,
                             'validation_error_rate': None if validation is None else 1-validation,
                             'generalization_gap': None if accuracy is None or validation is None else accuracy-validation,
                             'loss': last.get('loss'), 'elapsed_seconds': report.get('elapsed_seconds'),
                             'run_id': report.get('run_id'), 'seed': report.get('seed'),
                             'completed_at': report.get('completed_at'), 'error': report.get('error')})
    sequence_models = []
    for kind in temperature.KINDS:
        try:
            report = temperature.status(kind)
            history = report.get('history', [])
            last = history[-1] if history else {}
            selected = next((row for row in history if row['epoch']==report.get('best_epoch')), {})
            baseline = report.get('baseline_mae')
            mae = report.get('test_mae')
            sequence_models.append({'model': kind, 'status': report['status'], 'epochs_completed': len(history),
                                    'epochs_total': temperature.EPOCHS, 'best_epoch': report.get('best_epoch'),
                                    'splits': report.get('splits'), 'dataset_rows': report['dataset']['rows'],
                                    'lookback': temperature.LOOKBACK, 'loss': last.get('loss'),
                                    'validation_loss': selected.get('validation_loss'), 'validation_mae': selected.get('validation_mae'),
                                    'test_mae': mae, 'test_rmse': report.get('test_rmse'), 'baseline_mae': baseline,
                                    'mae_improvement': None if not baseline or mae is None else (baseline-mae)/baseline,
                                    'run_id': report.get('run_id'), 'seed': report.get('seed'), 'error': report.get('error')})
        except (OSError, ValueError, KeyError) as exc:
            sequence_models.append({'model': kind, 'status': 'unavailable', 'error': str(exc)})
    from backend.app import gate_result
    gates = []
    expected = {'AND': [0,0,0,1], 'OR': [0,1,1,1], 'XOR': [0,1,1,0]}
    for kind, outputs in expected.items():
        report = gate_result(kind, 0, 0)
        correct = sum(row['output']==output for row,output in zip(report['truth_table'],outputs))
        gates.append({'model': kind, 'cases': 4, 'correct': correct, 'accuracy': correct/4,
                      'epochs_completed': len(report['history']),
                      'strategy': 'Fixed multilayer weights' if kind=='XOR' else 'Learned perceptron'})
    return {'images': image_models, 'temperature': sequence_models, 'gates': gates,

            'temperature_note': 'Temperature metrics use chronological 70/15/15 splits and 14 observed days per input. Test MAE/RMSE come from the epoch with the lowest validation loss; final training loss is from the last epoch. Errors use the CSV temperature units. Split counts are sequence windows, not image counts.'}
