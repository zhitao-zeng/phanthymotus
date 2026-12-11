#!/usr/bin/env python3
"""Install pinned Fun-ASR-MLT-Nano-2512 GGML worker and model with SHA256 verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_BASE = (
    "http://172.28.4.81:34567/zengzhitao/embodied-ai/"
    "funasr-mlt-nano-ggml-jp61-q8-20261210"
)
JP511_CUDA_LIBRARIES = (
    "libcuda.so.1",
    "libcudart.so.11.0",
    "libcublas.so.11",
    "libcublasLt.so.11",
    "libnvidia-nvvm.so.4",
    "libnvidia-ptxjitcompiler.so.1",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(
    url: str,
    destination: Path,
    size: int | None = None,
    sha256: str | None = None,
    retries: int = 4,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if (
        size is not None
        and sha256
        and destination.is_file()
        and destination.stat().st_size == size
        and _sha256_file(destination) == sha256
    ):
        print(f"[funasr-mlt] reusing verified {destination.name}", flush=True)
        return

    # Use direct opener (bypass HTTP_PROXY for internal LAN artifact server).
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    temporary = destination.with_name(destination.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            digest = hashlib.sha256()
            written = 0
            request = urllib.request.Request(
                url, headers={"User-Agent": "phanthymotus-funasr-installer"}
            )
            with opener.open(request, timeout=180) as response, temporary.open("wb") as output:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    written += len(block)
                    if size and written % (128 << 20) < (1 << 20):
                        print(f"[funasr-mlt] {destination.name}: {written}/{size}", flush=True)
            if size is not None and written != size:
                raise RuntimeError(f"size mismatch for {url}: {written} != {size}")
            if sha256 is not None and digest.hexdigest() != sha256:
                raise RuntimeError(
                    f"sha256 mismatch for {url}: {digest.hexdigest()} != {sha256}"
                )
            temporary.replace(destination)
            return
        except Exception as error:
            temporary.unlink(missing_ok=True)
            if attempt == retries:
                raise
            print(f"[funasr-mlt] retry {attempt}/{retries} {url}: {error}", flush=True)
            time.sleep(2 * attempt)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--jp", required=True, choices=["61", "511"])
    parser.add_argument("--destination", default="/opt/funasr-mlt")
    parser.add_argument("--model", default="/opt/asr-models/funasr-mlt/model.gguf")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    print(f"[funasr-mlt] release base {base}", flush=True)
    manifest_path = Path("/tmp/funasr-mlt-release.json")
    fetch(base + "/release.json", manifest_path, sha256=args.manifest_sha256)
    manifest = json.loads(manifest_path.read_text())
    files = {item["path"]: item for item in manifest["files"]}

    worker_rel = f"jp{args.jp}/bin/funasr_mlt_worker"
    model_rels = [path for path in files if path.startswith("model/") and path.endswith(".gguf")]
    if worker_rel not in files:
        raise RuntimeError(f"release has no {worker_rel}")
    if len(model_rels) != 1:
        raise RuntimeError(f"expected exactly 1 model/*.gguf in release, got {model_rels}")
    model_rel = model_rels[0]

    destination = Path(args.destination)
    if args.jp == "511":
        # Only the ASR worker uses these libraries. Other plugins keep the image runtime.
        cuda_paths = [f"jp511/lib/{name}" for name in JP511_CUDA_LIBRARIES]
        missing = [path for path in cuda_paths if path not in files]
        if missing:
            raise RuntimeError("release is missing JetPack 5 CUDA files: " + ", ".join(missing))
        for path in cuda_paths:
            item = files[path]
            fetch(
                base + "/" + urllib.parse.quote(path),
                destination / "cuda-11.8" / "lib" / Path(path).name,
                size=item["size"],
                sha256=item["sha256"],
            )

    worker_target = destination / "bin" / "funasr_mlt_worker"
    w_item = files[worker_rel]
    print(f"[funasr-mlt] {worker_rel} -> {worker_target}", flush=True)
    fetch(
        base + "/" + urllib.parse.quote(worker_rel),
        worker_target,
        size=w_item["size"],
        sha256=w_item["sha256"],
    )
    worker_target.chmod(0o755)

    model_target = Path(args.model)
    m_item = files[model_rel]
    print(f"[funasr-mlt] {model_rel} -> {model_target}", flush=True)
    fetch(
        base + "/" + urllib.parse.quote(model_rel),
        model_target,
        size=m_item["size"],
        sha256=m_item["sha256"],
    )
    manifest_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
