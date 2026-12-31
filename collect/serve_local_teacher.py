"""Serve a pinned local vision model for the AndroidWorld collection pilot."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
from pathlib import Path
import threading
import time


LOG = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="66285546d2b821cf421d4f5eb2576359d3770cd3")
    parser.add_argument("--port", type=int, default=8126)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--model-id", default="autosearch-local-qwen3b")
    parser.add_argument("--source-model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--quantization", choices=["none", "nf4"], default="none")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh service log directory")
    args.output.mkdir(parents=True)

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    set_seed(42)
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision, local_files_only=True,
                                             min_pixels=50176, max_pixels=301056, use_fast=False)
    load_options = {}
    if args.quantization == "nf4":
        from transformers import BitsAndBytesConfig
        load_options = {"device_map": {"": "cuda:0"}, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)}
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True, **load_options,
    )
    if args.quantization == "none":
        model = model.to("cuda")
    model.eval()
    from collect.grounding_dataset import file_hash
    from collect import grounding_experiment
    lock = threading.Lock()
    counter = 0
    configuration = {"model_id": args.model_id, "source_model": args.source_model,
                     "revision": args.revision, "seed": 42, "precision": "bfloat16", "max_pixels": 301056,
                     "maximum_output_tokens": args.max_new_tokens, "paid_provider": False,
                     "quantization": args.quantization,
                     "double_quantization": args.quantization == "nf4",
                     "native_grounding_supported": True,
                     "grounding_recipe_sha256": file_hash(grounding_experiment.__file__)}
    (args.output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *values):
            LOG.info(format, *values)

        def send(self, code, data):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.send(200, {"status": "ready", **configuration})
            elif self.path == "/v1/models":
                self.send(200, {"object": "list", "data": [{"id": configuration["model_id"], "object": "model", "owned_by": "local"}]})
            else:
                self.send(404, {"error": "unknown_path"})

        def do_POST(self):
            nonlocal counter
            if self.path != "/v1/chat/completions":
                self.send(404, {"error": "unknown_path"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32 * 1024 * 1024:
                    raise ValueError("invalid_body_length")
                request = json.loads(self.rfile.read(length))
                if request.get("stream") or request.get("n", 1) != 1 or request.get("tools"):
                    raise ValueError("streaming_multiple_completions_and_tools_not_supported")
                if request.get("model") != configuration["model_id"]:
                    raise ValueError("unexpected_model_id")
                messages, images = [], []
                for message in request["messages"]:
                    content = message["content"]
                    if isinstance(content, str):
                        content = [{"type": "text", "text": content}]
                    converted = []
                    for item in content:
                        if item["type"] == "text":
                            converted.append({"type": "text", "text": item["text"]})
                        elif item["type"] == "image_url":
                            url = item["image_url"]["url"]
                            if not url.startswith("data:image/") or ";base64," not in url:
                                raise ValueError("only_inline_images_supported")
                            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))) as image:
                                images.append(image.convert("RGB"))
                            converted.append({"type": "image"})
                        else:
                            raise ValueError("unsupported_content_type")
                    messages.append({"role": message["role"], "content": converted})
                with lock:
                    counter += 1
                    prefix = args.output / f"request_{counter:06d}"
                    prefix.with_suffix(".json").write_text(json.dumps(request, ensure_ascii=False) + "\n", encoding="utf-8")
                    started = time.perf_counter()
                    grounding = None
                    if request.get("grounding") is not None:
                        from collect.androidworld_native_grounder import prepare_native_grounding_inputs

                        if len(images) != 1 or not isinstance(request["grounding"], dict):
                            raise ValueError("native_grounding_requires_one_image")
                        inputs, grounding = prepare_native_grounding_inputs(
                            processor, images[0], request["grounding"].get("instruction"), prefix.with_suffix(".grounding_source.png"))
                        prefix.with_suffix(".prepared.json").write_text(json.dumps(grounding, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        inputs = inputs.to("cuda")
                    else:
                        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                        inputs = processor(text=[text], images=images or None, return_tensors="pt").to("cuda")
                    cap = min(int(request.get("max_tokens") or args.max_new_tokens), args.max_new_tokens)
                    temperature = float(request.get("temperature", 0))
                    options = {"max_new_tokens": cap, "do_sample": temperature > 0}
                    if temperature > 0:
                        options.update(temperature=temperature, top_p=float(request.get("top_p", 1)))
                    with torch.inference_mode():
                        tokens = model.generate(**inputs, **options)
                    answer_tokens = tokens[0, inputs["input_ids"].shape[1]:]
                    answer = processor.tokenizer.decode(answer_tokens, skip_special_tokens=True)
                    result = {"id": f"chatcmpl-local-{counter:06d}", "object": "chat.completion", "created": int(time.time()),
                              "model": configuration["model_id"], "choices": [{"index": 0,
                              "message": {"role": "assistant", "content": answer},
                              "finish_reason": "length" if len(answer_tokens) >= cap else "stop"}],
                              "usage": {"prompt_tokens": inputs["input_ids"].shape[1], "completion_tokens": len(answer_tokens),
                                        "total_tokens": tokens.shape[1]}}
                    if grounding is not None:
                        result["grounding"] = grounding
                    prefix.with_suffix(".response.json").write_text(json.dumps({"response": result, "elapsed_seconds": time.perf_counter() - started,
                                                                               "actual_max_new_tokens": cap}, ensure_ascii=False) + "\n", encoding="utf-8")
                    self.send(200, result)
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as error:
                self.send(400, {"error": {"type": type(error).__name__, "message": str(error)}})
            except Exception:
                LOG.exception("Local generation failed")
                self.send(500, {"error": {"type": "generation_failed", "message": "Inspect local server log"}})

    LOG.info("Local teacher ready on 127.0.0.1:%d", args.port)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
