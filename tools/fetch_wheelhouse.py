#!/usr/bin/env python3
"""Pre-fetch pinned wheels into a local wheelhouse using curl.

pip's own downloader sustains ~1.4 MB/s on this host while curl reaches ~20 MB/s to the
same mirror URL, and neither aliyun nor tuna serves PEP 658 metadata (so pip must download
every full wheel just to resolve). Fetching the pinned set out-of-band and installing with
--find-links avoids both problems.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIRROR = "https://mirrors.aliyun.com/pypi/packages/"
PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"

# torch 2.5.1's pinned CUDA runtime deps, which pip would otherwise resolve one slow
# full-wheel download at a time. Versions come from torch's own requires_dist.
TORCH_CUDA_PINS = [
    ("nvidia-cuda-nvrtc-cu12", "12.4.127"),
    ("nvidia-cuda-runtime-cu12", "12.4.127"),
    ("nvidia-cuda-cupti-cu12", "12.4.127"),
    ("nvidia-cudnn-cu12", "9.1.0.70"),
    ("nvidia-cublas-cu12", "12.4.5.8"),
    ("nvidia-cufft-cu12", "11.2.1.3"),
    ("nvidia-curand-cu12", "10.3.5.147"),
    ("nvidia-cusolver-cu12", "11.6.1.9"),
    ("nvidia-cusparse-cu12", "12.3.1.170"),
    ("nvidia-nccl-cu12", "2.21.5"),
    ("nvidia-nvtx-cu12", "12.4.127"),
    ("nvidia-nvjitlink-cu12", "12.4.127"),
    ("triton", "3.1.0"),
]

WHEEL_TAGS = ("cp39", "abi3", "py3-none-any", "py2.py3-none-any")


def is_compatible(filename: str) -> bool:
    if filename.endswith("-none-any.whl"):
        return True
    # "x86_64" alone also matches macosx wheels, and "manylinux" alone matches aarch64.
    return "x86_64" in filename and "manylinux" in filename and "musllinux" not in filename


def read_pins(requirements: Path) -> list[tuple[str, str]]:
    pins: list[tuple[str, str]] = []
    for raw in requirements.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        match = re.fullmatch(r"([A-Za-z0-9._-]+)==([A-Za-z0-9._+!-]+)", line)
        if match:
            pins.append((match.group(1), match.group(2)))
    return pins


def pick_wheel(files: list[dict]) -> dict | None:
    candidates = [f for f in files if f["filename"].endswith(".whl") and is_compatible(f["filename"])]
    for tag in WHEEL_TAGS:
        for f in candidates:
            if tag in f["filename"]:
                return f
    # e.g. the nvidia-*-cu12 wheels are tagged py3-none-manylinux2014_x86_64.
    return candidates[0] if candidates else None


def resolve(pin: tuple[str, str]) -> tuple[str, str] | None:
    name, version = pin
    url = PYPI_JSON.format(name=name, version=version)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = json.load(response)
    except Exception as exc:  # noqa: BLE001 - report and let pip handle the leftover
        print(f"  SKIP {name}=={version}: metadata fetch failed ({exc})", flush=True)
        return None

    wheel = pick_wheel(data.get("urls", []))
    if wheel is None:
        print(f"  SKIP {name}=={version}: no cp39/pure wheel, pip will build it", flush=True)
        return None

    # files.pythonhosted.org is unreachable from this host; the path after /packages/ is
    # identical on the aliyun mirror.
    path = wheel["url"].split("/packages/", 1)[1]
    return wheel["filename"], MIRROR + path


def download(item: tuple[str, str], dest: Path) -> bool:
    filename, url = item
    target = dest / filename
    if target.is_file() and target.stat().st_size > 0:
        print(f"  have {filename}", flush=True)
        return True
    cmd = [
        "curl", "-sSL", "--fail", "--retry", "5", "--retry-delay", "3",
        "--connect-timeout", "20", "-C", "-", "-o", str(target), url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAIL {filename}: {result.stderr.strip()[:200]}", flush=True)
        target.unlink(missing_ok=True)
        return False
    size_mb = target.stat().st_size / 1e6
    print(f"  ok   {filename} ({size_mb:.1f} MB)", flush=True)
    return True


def main() -> int:
    requirements = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    dest.mkdir(parents=True, exist_ok=True)

    pins = read_pins(requirements) + TORCH_CUDA_PINS
    print(f"resolving {len(pins)} pinned packages via pypi.org JSON")
    with ThreadPoolExecutor(max_workers=8) as pool:
        resolved = [r for r in pool.map(resolve, pins) if r is not None]

    print(f"downloading {len(resolved)} wheels into {dest}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: download(item, dest), resolved))

    failed = results.count(False)
    print(f"wheelhouse: {results.count(True)} ok, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
