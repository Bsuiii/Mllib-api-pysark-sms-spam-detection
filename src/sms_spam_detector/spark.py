def create_spark_session(app_name: str = "SMS Spam Detector"):
    """Create a local Spark session for training and serving predictions."""
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
