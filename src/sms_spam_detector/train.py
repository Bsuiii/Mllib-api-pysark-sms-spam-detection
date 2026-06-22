from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .paths import DEFAULT_DATA_PATH, DEFAULT_MODEL_DIR
from .spark import create_spark_session


def load_training_data(spark, data_path: Path):
    from pyspark.sql.functions import col, length, lower, regexp_extract, trim, when

    raw = spark.read.text(str(data_path))

    cleaned = (
        raw.select(
            lower(trim(regexp_extract(col("value"), r"^([^\t]+)\t(.*)$", 1))).alias(
                "label"
            ),
            trim(regexp_extract(col("value"), r"^([^\t]+)\t(.*)$", 2)).alias(
                "message"
            ),
        )
        .dropna()
        .filter(col("label").isin("ham", "spam"))
        .filter(length(col("message")) > 0)
    )

    return cleaned.withColumn(
        "label_index",
        when(col("label") == "spam", 1.0).otherwise(0.0),
    )


def build_pipeline(num_features: int = 1 << 16):
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import NaiveBayes
    from pyspark.ml.feature import HashingTF, IDF, RegexTokenizer, StopWordsRemover

    tokenizer = RegexTokenizer(
        inputCol="message",
        outputCol="tokens",
        pattern=r"\W+",
        toLowercase=True,
        minTokenLength=2,
    )
    stop_words = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
    hashing_tf = HashingTF(
        inputCol="filtered_tokens",
        outputCol="term_frequency",
        numFeatures=num_features,
    )
    idf = IDF(inputCol="term_frequency", outputCol="features")
    classifier = NaiveBayes(
        labelCol="label_index",
        featuresCol="features",
        modelType="multinomial",
        smoothing=1.0,
    )

    return Pipeline(stages=[tokenizer, stop_words, hashing_tf, idf, classifier])


def evaluate_model(model, test_data):
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator

    predictions = model.transform(test_data)
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label_index", predictionCol="prediction"
    )

    accuracy = evaluator.setMetricName("accuracy").evaluate(predictions)
    f1 = evaluator.setMetricName("f1").evaluate(predictions)

    confusion = {
        f"{int(row['label_index'])}->{int(row['prediction'])}": row["count"]
        for row in predictions.groupBy("label_index", "prediction").count().collect()
    }

    return {
        "accuracy": round(float(accuracy), 4),
        "f1": round(float(f1), 4),
        "confusion": confusion,
        "test_rows": test_data.count(),
    }


def train_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    model_dir: Path = DEFAULT_MODEL_DIR,
    overwrite: bool = False,
    seed: int = 42,
):
    data_path = Path(data_path)
    model_dir = Path(model_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    spark = create_spark_session("SMS Spam Detector Training")
    try:
        data = load_training_data(spark, data_path).cache()
        row_count = data.count()
        if row_count < 10:
            raise ValueError("Training data must contain at least 10 labeled messages.")

        train_data, test_data = data.randomSplit([0.8, 0.2], seed=seed)
        if test_data.count() == 0:
            train_data, test_data = data, data

        pipeline = build_pipeline()
        model = pipeline.fit(train_data)
        metrics = evaluate_model(model, test_data)
        metrics["training_rows"] = train_data.count()
        metrics["total_rows"] = row_count

        if model_dir.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Model directory already exists: {model_dir}. Use --overwrite."
                )
            shutil.rmtree(model_dir)

        model_dir.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(model_dir))

        metrics_path = model_dir.parent / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics
    finally:
        spark.stop()


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Spark MLlib SMS spam model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    metrics = train_and_save(
        data_path=args.data,
        model_dir=args.model_dir,
        overwrite=args.overwrite,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
