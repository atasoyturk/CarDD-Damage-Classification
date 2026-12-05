"""Launch a local-only Gradio server, call its real HTTP API, and stop it."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from gradio_client import Client, handle_file
from PIL import Image

from vehicle_damage.demo import build_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--allow-smoke", action="store_true")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    torch.set_num_threads(2)
    app = build_demo(args.checkpoint, args.allow_smoke)
    try:
        app.launch(
            server_name="127.0.0.1",
            server_port=args.port,
            share=False,
            prevent_thread_lock=True,
            quiet=True,
        )
        client = Client(f"http://127.0.0.1:{args.port}", verbose=False)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "grayscale_input.png"
            Image.new("L", (70, 50), 150).save(source)
            result = client.predict(handle_file(str(source)), api_name="/predict")
            assert len(result) == 3 and "Tahmin" in result[2]
            assert len(result[0]["confidences"]) == 6
            assert Path(result[1]).is_file()
            print(
                json.dumps(
                    {
                        "local_http_prediction": "passed",
                        "six_class_scores": True,
                        "gradcam_image": True,
                        "grayscale_upload": True,
                    }
                )
            )
    finally:
        app.close()


if __name__ == "__main__":
    main()
