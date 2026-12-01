"""Install the pinned face model set during the Jetson image build."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener


def download(opener, base_url, model, directory):
    name, size, expected_hash = model["name"], model["bytes"], model["sha256"]
    if Path(name).name != name or not name.endswith(".onnx") or size <= 0:
        raise ValueError("invalid face model pin: " + name)
    url = base_url.rstrip("/") + "/" + quote(name, safe="")
    digest = hashlib.sha256()
    received = 0
    with opener.open(url, timeout=45) as response, (directory / name).open("xb") as output:
        while received < size:
            chunk = response.read(min(1024 * 1024, size - received))
            if not chunk:
                break
            output.write(chunk)
            digest.update(chunk)
            received += len(chunk)
        if received != size or response.read(1):
            raise ValueError("{}: expected exactly {} bytes".format(name, size))
        if digest.hexdigest() != expected_hash:
            raise ValueError(name + ": SHA-256 mismatch")
    (directory / name).chmod(0o644)
    print("Verified {} ({} bytes)".format(name, received), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    models = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not models:
        raise ValueError("face model manifest is empty")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # JuiceFS is on the build network. Ignore inherited external proxies.
    opener = build_opener(ProxyHandler({}))
    with tempfile.TemporaryDirectory(prefix=".face-models-", dir=args.output.parent) as temp:
        staging = Path(temp) / "verified"
        staging.mkdir()
        staging.chmod(0o755)
        for model in models:
            download(opener, args.base_url, model, staging)
        staging.rename(args.output)


if __name__ == "__main__":
    main()
