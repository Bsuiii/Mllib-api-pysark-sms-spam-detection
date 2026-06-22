# SMS Spam Detector with Spark MLlib

This app trains a Spark MLlib text-classification pipeline on the UCI SMS Spam
Collection and serves it through a small web UI.

## What it uses

- Spark DataFrames for loading and cleaning SMS messages
- MLlib `RegexTokenizer`, `StopWordsRemover`, `HashingTF`, and `IDF`
- MLlib `NaiveBayes` for spam/ham classification
- A Python standard-library web server for the browser interface

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 app.py
```

Open:

```text
http://127.0.0.1:8000
```

The UI can run before training. Predictions become available after the model is
trained and saved in `models/sms_spam_pipeline`.

## Train manually

```bash
python3 -m sms_spam_detector.train --overwrite
```

Training reads `data/SMSSpamCollection` by default. Metrics are saved to
`models/metrics.json`.

## Project layout

```text
app.py                         Web server and JSON API
data/SMSSpamCollection         UCI SMS Spam Collection dataset
src/sms_spam_detector/train.py Spark MLlib training pipeline
src/sms_spam_detector/predict.py Prediction helper
web/index.html                 App interface
web/static/                    CSS and JavaScript
```
