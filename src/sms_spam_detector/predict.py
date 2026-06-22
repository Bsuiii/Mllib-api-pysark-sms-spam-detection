from __future__ import annotations

from pathlib import Path

from .paths import DEFAULT_MODEL_DIR


def load_model(model_dir: Path = DEFAULT_MODEL_DIR):
    from pyspark.ml import PipelineModel

    return PipelineModel.load(str(model_dir))


def predict_message(spark, model, message: str):
    text = message.strip()
    if not text:
        raise ValueError("Message cannot be empty.")

    frame = spark.createDataFrame([(text,)], ["message"])
    row = model.transform(frame).select("prediction", "probability").first()

    probability = row["probability"].toArray().tolist()
    ham_probability = float(probability[0])
    spam_probability = float(probability[1])
    label = "spam" if int(row["prediction"]) == 1 else "ham"

    return {
        "label": label,
        "confidence": round(max(ham_probability, spam_probability), 4),
        "ham_probability": round(ham_probability, 4),
        "spam_probability": round(spam_probability, 4),
        "message": text,
    }
