from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
WEB = ROOT / "web"
STATIC = WEB / "static"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sms_spam_detector.paths import DEFAULT_DATA_PATH, DEFAULT_MODEL_DIR

METRICS_PATH = ROOT / "models" / "metrics.json"


def read_model_info():
    model_exists = (DEFAULT_MODEL_DIR / "metadata").exists()
    metrics = None

    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    return {
        "status": "trained" if model_exists else "model_missing",
        "algorithm": "Naive Bayes",
        "dataset": "UCI SMS Spam Collection",
        "model_dir": str(DEFAULT_MODEL_DIR),
        "data_path": str(DEFAULT_DATA_PATH),
        "metrics": metrics,
    }


class DetectorRuntime:
    def __init__(self):
        self.spark = None
        self.model = None
        self.error = None

    def ensure_ready(self):
        if self.model is not None and self.spark is not None:
            return

        if not (DEFAULT_MODEL_DIR / "metadata").exists():
            raise FileNotFoundError(
                "Model is not trained yet. Run: python3 -m sms_spam_detector.train --overwrite"
            )

        try:
            from sms_spam_detector.predict import load_model
            from sms_spam_detector.spark import create_spark_session

            self.spark = create_spark_session("SMS Spam Detector App")
            self.model = load_model(DEFAULT_MODEL_DIR)
            self.error = None
        except Exception as exc:
            self.error = exc
            raise


RUNTIME = DetectorRuntime()


class SpamDetectorHandler(BaseHTTPRequestHandler):
    server_version = "SMSSpamDetector/0.1"

    def do_GET(self):
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self.serve_file(WEB / "index.html")
            return
        if path == "/api/health":
            self.handle_health()
            return
        if path == "/api/model":
            self.handle_model_info()
            return
        if path.startswith("/static/"):
            requested = (WEB / path.lstrip("/")).resolve()
            if STATIC.resolve() in requested.parents:
                self.serve_file(requested)
                return
        self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/predict":
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length) or b"{}")
            message = str(payload.get("message", ""))

            RUNTIME.ensure_ready()

            from sms_spam_detector.predict import predict_message

            result = predict_message(RUNTIME.spark, RUNTIME.model, message)
            self.send_json(result)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except ModuleNotFoundError as exc:
            self.send_json(
                {
                    "error": f"Missing dependency: {exc.name}",
                    "setup": "Run: python3 -m pip install -e .",
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        except FileNotFoundError as exc:
            self.send_json(
                {
                    "error": str(exc),
                    "status": "model_missing",
                    "train": "python3 -m sms_spam_detector.train --overwrite",
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        except Exception as exc:
            self.send_json(
                {
                    "error": str(exc),
                    "trace": traceback.format_exc(limit=2),
                },
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def handle_health(self):
        try:
            RUNTIME.ensure_ready()
            model_info = read_model_info()
            self.send_json(
                {
                    "status": "ready",
                    "model_dir": str(DEFAULT_MODEL_DIR),
                    "data_path": str(DEFAULT_DATA_PATH),
                    "model": model_info,
                }
            )
        except ModuleNotFoundError as exc:
            self.send_json(
                {
                    "status": "setup_required",
                    "error": f"Missing dependency: {exc.name}",
                    "setup": "Run: python3 -m pip install -e .",
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        except FileNotFoundError as exc:
            self.send_json(
                {
                    "status": "model_missing",
                    "error": str(exc),
                    "train": "python3 -m sms_spam_detector.train --overwrite",
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        except Exception as exc:
            self.send_json(
                {
                    "status": "error",
                    "error": str(exc),
                },
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def handle_model_info(self):
        model_info = read_model_info()
        status = (
            HTTPStatus.OK
            if model_info["status"] == "trained"
            else HTTPStatus.SERVICE_UNAVAILABLE
        )
        self.send_json(model_info, status)

    def serve_file(self, path: Path):
        if not path.exists() or not path.is_file():
            self.send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
            return

        content_type, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload, status=HTTPStatus.OK):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))


def parse_args():
    parser = argparse.ArgumentParser(description="Run the SMS spam detector web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main():
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), SpamDetectorHandler)
    print(f"SMS spam detector running at http://{args.host}:{args.port}")
    print("The first prediction may take longer while Spark starts.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        if RUNTIME.spark is not None:
            RUNTIME.spark.stop()
        server.server_close()


if __name__ == "__main__":
    main()
