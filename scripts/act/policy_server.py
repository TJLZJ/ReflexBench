"""Serve a saved LeRobot ACT checkpoint to the official ReflexBench evaluator."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import time

import numpy as np
from PIL import Image
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--port", type=int, default=20954)
args = p.parse_args()
torch.set_num_threads(4)
policy = ACTPolicy.from_pretrained(args.checkpoint).to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, args.checkpoint,
    preprocessor_overrides={"device_processor": {"device": "cuda"}})
stats = {"predictions": 0, "resets": 0, "errors": 0, "checkpoint": args.checkpoint}


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload, status=200):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/stats":
            return self.send_json(stats)
        if self.path != "/info":
            return self.send_json({"error": "not found"}, 404)
        self.send_json({"action_dim": 8, "action_horizon": policy.config.chunk_size,
                        "model_name": "ACT", "control_mode": "joint_pos"})

    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/reset":
                policy.reset()
                stats["resets"] += 1
                return self.send_json({"status": "ok"})
            if self.path != "/predict":
                return self.send_json({"error": "not found"}, 404)
            start = time.perf_counter()
            assert data["control_mode"] == "joint_pos"
            prop = data["proprioception"]
            state = np.concatenate([prop["joint_positions"], prop["gripper_state"]], axis=-1)
            batch = {"observation.state": torch.as_tensor(state, dtype=torch.float32)}
            for camera in ("fixed_cam", "wrist_cam"):
                images = []
                for value in data["images"][camera]:
                    if isinstance(value, list):
                        value = value[-1]
                    im = np.array(Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB"))
                    assert im.shape == (224, 224, 3)
                    images.append(torch.from_numpy(im).permute(2, 0, 1).float() / 255)
                batch[f"observation.images.{camera}"] = torch.stack(images)
            with torch.inference_mode():
                actions = post(policy.predict_action_chunk(pre(batch)))
            assert actions.shape == (data["num_envs"], policy.config.chunk_size, 8)
            assert torch.isfinite(actions).all()
            stats["predictions"] += 1
            stats["last_action_shape"] = list(actions.shape)
            actions = actions.cpu().tolist()
            self.send_json({"actions": actions, "latency_s": time.perf_counter() - start})
        except Exception as exc:
            stats["errors"] += 1
            import traceback
            traceback.print_exc()
            self.send_json({"error": str(exc)}, 400)

    def log_message(self, fmt, *args):
        # Predictions are frequent; preserve failures without per-step log noise.
        if args[1] != "200":
            super().log_message(fmt, *args)


print(f"ACT server ready on 127.0.0.1:{args.port}", flush=True)
HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
