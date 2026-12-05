# Lab 2 extension (Checkpoint 4): MedNIST classifier refactored into four Operators
#   Loader -> Inference -> ConfidenceCheck -> ResultWriter
# Based on apps/mednist_classifier_monaideploy (MONAI Deploy App SDK 3.5.0).
# Teaching example only: an image-type classifier, NOT a diagnostic model.
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from monai.deploy.conditions import CountCondition
from monai.deploy.core import AppContext, Application, Fragment, Image, Operator, OperatorSpec

MEDNIST_CLASSES = ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]
MODEL_VERSION = "1.0"


def _find_model_file(model_path: Path) -> Path:
    """Accepts a model file, or a folder that contains one (MAP mounts models under a folder)."""
    model_path = Path(model_path)
    if model_path.is_file():
        return model_path
    if model_path.is_dir():
        for pattern in ("*.zip", "*.ts", "*.pt", "*/*.zip", "*/*.ts", "*/*.pt"):
            found = sorted(model_path.glob(pattern))
            if found:
                return found[0]
    raise FileNotFoundError(f"No TorchScript model found at {model_path}")


class LoaderOperator(Operator):
    """Reads one JPEG/PNG file and emits it as a grayscale Image.

    Output port "image": monai.deploy.core.Image, ndarray (H, W) uint8, metadata {"file_name": str}
    """

    def __init__(self, fragment: Fragment, *args, input_path: Path, **kwargs):
        self.input_path = Path(input_path)
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.output("image")

    def compute(self, op_input, op_output, context):
        from PIL import Image as PILImage

        path = self.input_path
        if path.is_dir():  # same behaviour as the official loader: take the first file
            path = sorted(p for p in path.glob("*.*") if p.is_file())[0]
        arr = np.asarray(PILImage.open(path).convert("L"))
        logging.info(f"[loader] {path.name} shape={arr.shape} dtype={arr.dtype}")
        op_output.emit(Image(arr, metadata={"file_name": path.name}), "image")


class InferenceOperator(Operator):
    """Pre-processing (same as training) + TorchScript inference + softmax.

    Input port  "image":      Image (H, W) uint8
    Output port "prediction": dict {image, prediction, confidence, probabilities, inference_time_ms, ...}
    """

    def __init__(self, fragment: Fragment, *args, model_path: Path, **kwargs):
        import torch

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_file = _find_model_file(model_path)
        self.model_sha256 = hashlib.sha256(self.model_file.read_bytes()).hexdigest()
        self.model = torch.jit.load(str(self.model_file), map_location=self.device).eval()
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("image")
        spec.output("prediction")

    def compute(self, op_input, op_output, context):
        import torch
        from monai.transforms import Compose, EnsureChannelFirst, EnsureType, ScaleIntensity

        image = op_input.receive("image")
        transform = Compose([EnsureChannelFirst(channel_dim="no_channel"), ScaleIntensity(), EnsureType()])
        x = transform(np.array(image.asnumpy()))[None].float().to(self.device)  # (1, 1, 64, 64)

        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(x)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))

        result = {
            "image": image.metadata().get("file_name", ""),
            "prediction": MEDNIST_CLASSES[idx],
            "confidence": round(float(probs[idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(MEDNIST_CLASSES, probs)},
            "model_version": MODEL_VERSION,
            "model_sha256": self.model_sha256,
            "device": str(self.device),
            "inference_time_ms": round(elapsed_ms, 2),
        }
        logging.info(f"[inference] {result['prediction']} confidence={result['confidence']}")
        op_output.emit(result, "prediction")


class ConfidenceCheckOperator(Operator):
    """Adds review_required=True when confidence is below the threshold.

    Input port "prediction" (dict) -> Output port "checked" (same dict + review_required, threshold)
    """

    def __init__(self, fragment: Fragment, *args, threshold: float = 0.9, **kwargs):
        self.threshold = float(threshold)
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("prediction")
        spec.output("checked")

    def compute(self, op_input, op_output, context):
        result = dict(op_input.receive("prediction"))
        result["confidence_threshold"] = self.threshold
        result["review_required"] = bool(result["confidence"] < self.threshold)
        logging.info(f"[confidence_check] review_required={result['review_required']}")
        op_output.emit(result, "checked")


class ResultWriterOperator(Operator):
    """Writes the result dict as output.json (machine-readable schema)."""

    def __init__(self, fragment: Fragment, *args, output_folder: Path, **kwargs):
        self.output_folder = Path(output_folder)
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("result")

    def compute(self, op_input, op_output, context):
        result = op_input.receive("result")
        self.output_folder.mkdir(parents=True, exist_ok=True)
        out = self.output_folder / "output.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        logging.info(f"[writer] wrote {out}")


class App(Application):
    """MedNIST classifier with four single-responsibility Operators."""

    name = "mednist_4ops_app"
    version = "1.0"

    def compose(self):
        app_context: AppContext = Application.init_app_context(self.argv)
        threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.9"))

        loader = LoaderOperator(self, CountCondition(self, 1), input_path=Path(app_context.input_path), name="loader")
        inference = InferenceOperator(self, model_path=Path(app_context.model_path), name="inference")
        check = ConfidenceCheckOperator(self, threshold=threshold, name="confidence_check")
        writer = ResultWriterOperator(self, output_folder=Path(app_context.output_path), name="result_writer")

        self.add_flow(loader, inference, {("image", "image")})
        self.add_flow(inference, check, {("prediction", "prediction")})
        self.add_flow(check, writer, {("checked", "result")})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    App().run()
