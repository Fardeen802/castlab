# CastLab

Local React + FastAPI workspace for ANN, CNN and ResNet casting-image classification.

## Run

From this project directory:

```sh
python3 -m pip install --target backend/.deps -r backend/requirements.txt
npm install --prefix frontend
./run.sh
```

Open http://localhost:5173 and select ANN, CNN or ResNet in the left sidebar, then click **Train**. Keep the backend running until training finishes. Run one backend worker; jobs and progress are held in memory.

Each run selects exactly 1,000 training images (500 defective and 500 OK, deterministic seed 42), resizes to 64×64 grayscale, and trains for 30 epochs with Adam, learning rate 0.001 and batch size 32. All 715 images in the separate test folder are used for evaluation each epoch; they are never used for gradient updates. Treat this as validation data; use another untouched dataset for final evaluation.

Dataset: `dataset_casting/casting_data/casting_data/{train,test}/{def_front,ok_front}`.

ANN: Flatten → Linear(4096,128) → ReLU → Linear(128,32) → ReLU → Linear(32,2).

CNN: Conv(1,8) → ReLU → MaxPool → Conv(8,16) → ReLU → MaxPool → AdaptiveAvgPool(4,4) → Flatten → Linear(256,32) → ReLU → Linear(32,2).

Completed runs save weights and model metadata to `backend/checkpoints/ann.pt` , `cnn.pt` or `resnet.pt`. Starting the same model again replaces that checkpoint. The dashboard shows live loss, training accuracy, validation accuracy and epoch history. Completed metrics and epoch history are stored per model in JSON files beside the checkpoints and restored after backend restart. In-progress runs are not resumed after a restart.

ResNet is a compact custom residual network trained from scratch, with 16- and 32-channel residual blocks, batch normalization, global average pooling and a two-class output. It is not pretrained ResNet-18. All three models use the same 1,000-image / 30-epoch settings. Selecting an already-trained model displays its saved results; click Retrain to replace them.

## Repository contents

Source code, saved per-model metrics and small trained checkpoints are included. Image datasets, installed dependencies and build output are kept local. Before training on another machine, place the casting dataset at the directory shown above. Existing saved training results can be viewed without retraining.

## Logic gates

The sidebar includes AND, OR and XOR. Choose binary inputs to see backend predictions, the complete truth table, an output graph and network parameters. AND and OR also show mistakes per training epoch. The API imports the implementations directly from `backend/models/perceptronAND.py`, `perceptronOR.py` and `XOR_Multilayer.py`. XOR uses fixed OR/NAND hidden perceptrons and an AND output; it does not have a training curve.

## Starting and stopping the app

After the one-time dependency installation above, open Terminal and run:

```sh
cd /Users/fardeen/Desktop/CollegeProjects
./run.sh
```

Keep Terminal open, then visit http://127.0.0.1:5173. Press Control+C in that terminal to stop both servers. If a port is already in use, stop the earlier app terminal before starting another copy.
