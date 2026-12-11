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

## EfficientNet and ConvNet

Both new sidebar options use exactly 1,000 training images and 30 epochs, with the same separate 715-image validation folder as the existing models.

- **EfficientNet**: torchvision EfficientNet-B0 with ImageNet weights, a frozen backbone and a trainable two-class head. The first run downloads the official weights into `backend/.deps/torchhub`. Existing 64px grayscale inputs are expanded to RGB, resized to 224px and ImageNet-normalized. Frozen features are cached in memory during training. The head uses Adam at 0.003 with cosine decay.
- **ConvNet**: six convolution layers (16, 32, 64 channels), batch normalization, pooling, a 128-unit dense layer and dropout. Trained from scratch with Adam at 0.001 and cosine decay.

Run training without the web server:

```sh
PYTHONPATH=backend/.deps python3 -m backend.train_cli EfficientNet ConvNet
```

The dashboard displays measured final-epoch metrics, not a promised accuracy. The existing `test` folder is used as validation throughout training; an additional untouched dataset is needed for an unbiased final test. Saved checkpoints contain the full model weights and epoch history.

EfficientNet implementation reference: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html

## Test an uploaded image

Open **Testing** in the sidebar, choose any trained image model, import a JPEG/PNG/WebP image (up to 5 MB), then click **Predict image**. The page shows an image preview, Defective/OK prediction and both class scores. It loads saved weights without retraining or downloading pretrained weights. Uploaded images are processed in memory and are not saved.

Inference uses the training preprocessing: grayscale, 64×64 pixels, values divided by 255. EfficientNet applies its additional RGB expansion, 224px resize and normalization inside the model. Only casting inspection images similar to the dataset are meaningful inputs; the score is not a guarantee of correctness.

API: `GET /api/testing/models` lists checkpoint availability. `POST /api/predict?model=EfficientNet` accepts the image bytes as its request body and returns prediction and class scores. Invalid images, unsupported formats and oversized uploads return readable errors.

## Daily temperature forecasting

The **Logic & Sequence Models** sidebar section includes **Simple RNN**, **LSTM**, and **GRU**, using the local `temperatureDATASET.csv` (`Date,Temp`, dates in day-month-year format). Each is trained from scratch with one 32-unit recurrent layer and a linear regression output. A 14-day window predicts the following day. Each model trains for 30 epochs with Adam at 0.001, batch size 64, MSE loss and gradient clipping.

The earliest 70% of rows supply training targets, the next 15% validation targets, and the final 15% test targets. Scaling mean/std are calculated from training rows only. Sequences crossing missing dates are skipped. Input context for validation/test uses preceding observed values; this is rolling one-day-ahead evaluation, not a recursive forecast. The best validation-loss checkpoint is used for held-out test MAE/RMSE and future prediction. A previous-day persistence baseline is reported for comparison.

Choose a sequence model to view saved metrics and graphs, click **Train model** or **Retrain model** to train, and click **Predict next day** to forecast the day after the CSV's final date. This dataset ends on 1990-12-31, so its next forecast is for 1991-01-01, not tomorrow's live weather. Units are inherited from the CSV. Results and weights are saved under `backend/temperature_checkpoints/`. Changing the CSV invalidates existing forecasts until retraining. No external weather API or pretrained weights are used.
