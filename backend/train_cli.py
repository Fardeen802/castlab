"""Run selected models: PYTHONPATH=backend/.deps python3 -m backend.train_cli EfficientNet ConvNeXt"""
import argparse
import time
from backend import training


def main():
    parser = argparse.ArgumentParser(description='Train on 1,000 casting images for 30 epochs')
    parser.add_argument('models', nargs='+', choices=training.KINDS)
    args = parser.parse_args()
    for kind in args.models:
        training.start(kind)
        epoch = 0
        while True:
            result = training.snapshot(kind)
            history = result['history']
            if history and history[-1]['epoch'] != epoch:
                epoch = history[-1]['epoch']
                print(kind, history[-1], flush=True)
            if result['status'] != 'training':
                if result['status'] != 'completed':
                    raise RuntimeError(result['error'])
                print(kind, 'completed', flush=True)
                break
            time.sleep(1)


if __name__ == '__main__':
    main()
