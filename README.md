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

Each run selects exactly 1,000 training images (500 defective and 500 OK, using a fresh seed for each run), resizes to 64×64 grayscale, and trains for 30 epochs with Adam, learning rate 0.001 and batch size 32. All 715 images in the separate test folder are used for evaluation each epoch; they are never used for gradient updates. Treat this as validation data; use another untouched dataset for final evaluation.

Dataset: `dataset_casting/casting_data/casting_data/{train,test}/{def_front,ok_front}`.

ANN: Flatten → Linear(4096,128) → ReLU → Linear(128,32) → ReLU → Linear(32,2).

CNN: Conv(1,8) → ReLU → MaxPool → Conv(8,16) → ReLU → MaxPool → AdaptiveAvgPool(4,4) → Flatten → Linear(256,32) → ReLU → Linear(32,2).

**Session-only training.** Run one backend worker. Click Train before prediction. Switching screens or refreshing the browser keeps the backend session alive. Retraining immediately discards the selected model. Stopping the backend clears all trained models and reports. The app ignores old checkpoints. Datasets and pretrained base weights can remain on disk.

ResNet is a compact custom residual network trained from scratch, with 16- and 32-channel residual blocks, batch normalization, global average pooling and a two-class output. It is not pretrained ResNet-18. All three models use the same 1,000-image / 30-epoch settings. Selecting an already-trained model displays its session results; click Retrain to replace them.

## Repository contents

Train an image model under CNN Models before using Prediction. Previous image weights and metrics were moved to the local data/image-checkpoints-backup directory. Image datasets, installed dependencies and build output are kept local. Before training on another machine, place the casting dataset at the directory shown above.

## Logic gates

Open Basic Models, select AND, OR or XOR and click Train. Change either input to see the neuron values, decision boundaries, output graph and truth table. XOR learns OR and NAND hidden neurons and an AND output using supervised perceptron updates. Its training curve sums mistakes across all three neurons.

## Starting and stopping the app

After the one-time dependency installation above, open Terminal and run:

```sh
cd /Users/fardeen/Desktop/CollegeProjects
./run.sh
```

Keep Terminal open, then visit http://127.0.0.1:5173. Press Control+C in that terminal to stop both servers. If a port is already in use, stop the earlier app terminal before starting another copy.

## EfficientNet and ConvNeXt

Both new sidebar options use exactly 1,000 training images and 30 epochs, with the same separate 715-image validation folder as the existing models.

- **EfficientNet**: torchvision EfficientNet-B0 with ImageNet weights, a frozen backbone and a trainable two-class head. The first run downloads the official weights into `backend/.deps/torchhub`. Existing 64px grayscale inputs are expanded to RGB, resized to 224px and ImageNet-normalized. Frozen features are cached in memory during training. The head uses Adam at 0.003 with cosine decay.
- **ConvNeXt**: standard torchvision ConvNeXt-Tiny with frozen ImageNet-1K weights and a new two-class linear classifier. Grayscale 64px inputs are expanded to RGB, resized to 128px and ImageNet-normalized. Features are cached once; the head trains for 30 epochs with Adam at 0.003 and cosine decay. The 128px size is a CPU-friendly project configuration; torchvision’s reference pretrained transform uses 224px.

Optional standalone training runs in its own process. Its models disappear on exit and cannot be used by the web server.

```sh
PYTHONPATH=backend/.deps python3 -m backend.train_cli EfficientNet ConvNeXt
```

The dashboard displays measured final-epoch metrics, not a promised accuracy. The existing `test` folder is used as validation throughout training; an additional untouched dataset is needed for an unbiased final test.

EfficientNet implementation reference: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html

## Test an uploaded image

Open **Prediction** in the sidebar, choose any trained image model, import a JPEG/PNG/WebP image (up to 5 MB), then click **Predict image**. The page shows an image preview, Defective/OK prediction and both class scores. It uses the active session model without retraining. ConvNeXt downloads its frozen backbone on first use only if it is not already in the local dependency cache. Uploaded images are processed in memory and are not saved.

Inference uses the training preprocessing: grayscale, 64×64 pixels, values divided by 255. EfficientNet applies its additional RGB expansion, 224px resize and normalization inside the model. Only casting inspection images similar to the dataset are meaningful inputs; the score is not a guarantee of correctness.

API: `GET /api/testing/models` lists models trained in this session. `POST /api/predict?model=EfficientNet` accepts the image bytes as its request body and returns prediction and class scores. Invalid images, unsupported formats and oversized uploads return readable errors.

## Daily temperature forecasting

The **Logic & Sequence Models** sidebar section includes **Simple RNN**, **LSTM**, and **GRU**, using the local `temperatureDATASET.csv` (`Date,Temp`, dates in day-month-year format). Each is trained from scratch with one 32-unit recurrent layer and a linear regression output. A 14-day window predicts the following day. Each model trains for 30 epochs with Adam at 0.001, batch size 64, MSE loss and gradient clipping.

The earliest 70% of rows supply training targets, the next 15% validation targets, and the final 15% test targets. Scaling mean/std are calculated from training rows only. Sequences crossing missing dates are skipped. Input context for validation/test uses preceding observed values; this is rolling one-day-ahead evaluation, not a recursive forecast. The model with the lowest validation loss is used for held-out test MAE/RMSE and future prediction. A previous-day persistence baseline is reported for comparison.

Choose a sequence model to view session metrics and graphs, click **Train model** or **Retrain model** to train, and click **Predict next day** to forecast the day after the CSV's final date. This dataset ends on 1990-12-31, so its next forecast is for 1991-01-01, not tomorrow's live weather. Units are inherited from the CSV. Changing the CSV invalidates existing forecasts until retraining. No external weather API or pretrained weights are used.

## Retraining behavior

Retrain starts a fresh experiment with new initialization, batch order, and a recorded random seed. For casting models it also selects a new balanced 1,000-image sample; the validation folder stays fixed. EfficientNet retains its frozen pretrained backbone and restarts the classifier. Temperature models keep the same chronological splits and train-only scaling while changing initialization and batch order.

## Dataset exploration

Open **Dataset exploration** in the sidebar to inspect both local datasets without starting training. **Casting images** shows total counts, train/test class balance, and sample thumbnails filterable by folder and class. Counts cover supported image filenames, and sample dimensions are not a full dataset integrity audit. **Temperature CSV** shows descriptive statistics, a monthly-mean trend, histogram, seasonal/yearly means, missing/invalid/duplicate checks, and a searchable paginated reading table. Statistics use valid dated readings and retain the CSV's units. Missing days are reported without imputing values or changing files. Use **Refresh data** after changing a dataset; exploration does not poll continuously.



## Frontend design

The local React frontend follows the blue-and-white academic dashboard style of the [Malaria Cell Recognition reference](https://github.com/saikiranreddyannem/Deeplearning/tree/main/Malariacellrecognition), adapted to this project’s casting and temperature data. Navigation includes a live project dashboard, dataset exploration, grouped training histories, comparison, prediction, temperature models, and logic gates. Model implementations and evaluation protocols are unchanged by the frontend redesign.

## Model overview evaluation

The model overview displays side-by-side accuracy and loss bars for training, validation and the casting test folder. The casting test folder is also used for validation, so those two evaluations do not represent independent splits.

## NLP Models

Open **NLP Models** below Sequential Models. Click **Train** to run BIO tagging, WordPiece alignment and BERT fine-tuning together. All three stages share one page with five training and validation epochs. Starting a new skill run clears the previous NLP report. The worker can take several minutes.

Place news_summary.csv from [Kaggle News Summary](https://www.kaggle.com/datasets/sunnysai12345/news-summary) under data/news/. The worker uses the sibling DeepLearning/.venv if present. For another installation, install torch and transformers (tested with 2.15.0 and 5.27.1 respectively) and set NER_PYTHON to that interpreter's absolute path before starting run.sh. The first run needs Hugging Face access unless the models are local. Set NER_TEACHER and NER_BASE to local checkpoint paths or use data/news/teacher and data/news/base.

1. Skill 19 takes the first 120 distinct nonempty headlines and generates provisional BIO tags with [dslim/bert-base-NER](https://huggingface.co/dslim/bert-base-NER). News Summary has no human NER annotations.
2. Skill 20 uses bert-base-cased, 40 positions per example and first-subtoken supervision. The backend holds input IDs, masks, tokens, label IDs and the label mapping.
3. Skill 21 fine-tunes BERT for five epochs. The worker streams metrics and validation predictions to the backend and releases the model when it finishes.

The app keeps NLP results in the active backend process.

## GPT-2 · Summary

Dataset 2 and model 2 in the allocation sheet are News Summary and GPT-2. Select Summarisation NLP, click Train once per session, choose a news article or paste text, then click Summarise. The page requests a fresh summary before enabling Draft headline. The local worker uses the same Python environment as News NER.

Place news_summary.csv in data/news. The worker uses openai-community/gpt2 or the local data/news/gpt2/base directory.

The first 120 distinct eligible article prefixes provide 96 training and 24 validation examples. A regularized linear ranker on frozen GPT-2 embeddings predicts word overlap with the reference text. Adam trains for 30 epochs with batches of 32 sentences. Each epoch reports sentence score MSE and summary ROUGE-1 F1 on the 96 training and 24 validation articles. The dashboard polls GET /api/news/gpt2/training for live progress. It scores the first eight eligible sentences using up to 48 tokens each, adds a position bonus and selects up to two sentences in source order. The optional headline uses three training examples in the prompt and up to 180 input tokens. Verify generated facts manually.

## Transformers → Transformer from Scratch

Adapted from DeepLearning/tranformer_scratch.py. Uses data/news/news_summary.csv. Each example contains a headline and full article (ctext). The 90/10 split keeps distinct article bodies together and skips missing pairs. Click Train to start 1,000 random-batch updates on CPU. Loss is sampled at step 1 and every 100 steps using a fixed held-out batch for validation. Generate text accepts a starting passage and samples up to 500 new characters. The model and report are local to the backend session. This character model is independent of GPT-2 summarisation.

## Transformers → Vision Transformer

The casting ViT adapts DeepLearning/visionTransformer_fromScratch.py. It uses 64 non-overlapping 8×8 patches from a 64×64 grayscale image, learned positions, two encoder blocks with four attention heads each, mean pooling and two class logits. Training uses the same 1,000 balanced casting images per run, Adam at 0.001, batch size 32 and 30 epochs as the custom CNN. The test folder supplies validation metrics each epoch. After training, select Vision Transformer under Prediction in the same backend session. No trained weights are written to disk.
