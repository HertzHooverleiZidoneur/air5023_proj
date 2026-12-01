"""Run the pinned Octo inference service in the isolated model environment."""
import argparse
import base64
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_bootstrap import activate
activate()

from vla.octo_contract import ACTION_SHAPE, CHECKPOINT_DIR, CHECKPOINT_ID, CHECKPOINT_STEP, DATASET, IMAGE_SHAPE, SERVER_PORT


class OctoRuntime:
    def __init__(self):
        import jax
        from octo.model.octo_model import OctoModel

        self.random_key = jax.random.PRNGKey
        self.model = OctoModel.load_pretrained(str(CHECKPOINT_DIR), step=CHECKPOINT_STEP)
        self.statistics = self.model.dataset_statistics[DATASET]["action"]

    def metadata(self):
        return {"checkpoint_id": CHECKPOINT_ID, "dataset": DATASET,
                "action_min": self.statistics["min"].tolist(), "action_max": self.statistics["max"].tolist()}

    @lru_cache(maxsize=16)
    def tasks(self, instruction):
        return self.model.create_tasks(texts=[instruction])

    def predict(self, request):
        instruction = request["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Expected a nonempty manipulation instruction")
        mask = request["timestep_pad_mask"]
        if mask not in ([False, True], [True, True]):
            raise ValueError("Expected a two-frame history mask with a valid current frame")
        seed = request["seed"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected a 32-bit unsigned sampling seed")
        frames = np.frombuffer(base64.b64decode(request["frames_rgb"], validate=True), dtype=np.uint8)
        frames = frames.reshape(IMAGE_SHAPE)

        actions = np.asarray(self.model.sample_actions(
            {"image_primary": frames[None], "timestep_pad_mask": np.array([mask], dtype=bool)},
            self.tasks(instruction), rng=self.random_key(seed),
            unnormalization_statistics=self.statistics,
        ))
        if actions.shape != (1, *ACTION_SHAPE) or not np.isfinite(actions).all():
            raise RuntimeError("Octo returned unexpected or non-finite actions")
        return {"actions": actions[0].tolist()}


class OctoHandler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, self.server.runtime.metadata())
        else:
            self.reply(404, {"error": "Unknown Octo endpoint"})

    def do_POST(self):
        if self.path != "/predict":
            self.reply(404, {"error": "Unknown Octo endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Expected an Octo prediction request of at most 1 MiB")
            payload = json.loads(self.rfile.read(length))
            prediction = self.server.runtime.predict(payload)
        except (ValueError, KeyError, TypeError) as error:
            self.reply(400, {"error": str(error)})
        except Exception:
            logging.exception("Octo model prediction failed")
            self.reply(500, {"error": "Octo model prediction failed"})
        else:
            self.reply(200, prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=SERVER_PORT)
    args = parser.parse_args()
    if not (CHECKPOINT_DIR / "config.json").is_file():
        parser.error("Run bash 02_manipulation_vla/install_octo.sh first")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print(f"Loading {CHECKPOINT_ID}", flush=True)
    runtime = OctoRuntime()
    with HTTPServer(("127.0.0.1", args.port), OctoHandler) as server:
        server.runtime = runtime
        print(f"Octo available at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
