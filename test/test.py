"""Basic integration checks for the AI-CLS FastAPI service.

运行前请确保 FastAPI 服务已经启动（例如 `python main.py`）。
该脚本会：

1. 调用 `/health` 检查服务是否就绪。
2. 按文件名前缀（如 `obj1-`、`obj2-`）分组图片，
   对每组的首张图片调用 `/predict-category`。
3. 若某组包含 2~3 张图片，则将该组图片一并调用 `/predict-category-batch`。

可以设置环境变量 `AI_CLS_BASE_URL` 指定服务地址，默认 `http://127.0.0.1:5101`。
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import httpx

BASE_URL = os.environ.get("AI_CLS_BASE_URL", "http://127.0.0.1:5101")
TEST_IMAGE_DIR = Path(__file__).resolve().parent / "img"
MAX_BATCH = 3


def iter_test_images(limit: int | None = None) -> Iterable[Path]:
    files = sorted(TEST_IMAGE_DIR.glob("*"))
    count = 0
    for path in files:
        if not path.is_file():
            continue
        yield path
        count += 1
        if limit is not None and count >= limit:
            break


def load_image_bytes(path: Path) -> bytes:
    with path.open("rb") as handle:
        return handle.read()


def main() -> None:
    if not TEST_IMAGE_DIR.exists():
        raise SystemExit(f"测试图片目录不存在: {TEST_IMAGE_DIR}")

    grouped_images: dict[str, list[Path]] = defaultdict(list)
    for image_path in iter_test_images():
        key = image_path.stem.split("-")[0]
        grouped_images[key].append(image_path)

    if not grouped_images:
        raise SystemExit("test/img 目录中没有图片文件")

    with httpx.Client(base_url=BASE_URL, timeout=30.0) as client:
        print(f"Checking health endpoint at {BASE_URL}/health ...")
        health_resp = client.get("/health")
        health_resp.raise_for_status()
        print("Health response:", health_resp.json())

        for group, images in sorted(grouped_images.items()):
            first_image = images[0]
            print(f"\n[{group}] Testing /predict-category with {first_image.name} ...")
            single_resp = client.post(
                "/predict-category",
                files={"image": (first_image.name, load_image_bytes(first_image), "image/jpeg")},
            )
            single_resp.raise_for_status()
            print("Single prediction:", single_resp.json())

            limited = images[:MAX_BATCH]
            if len(limited) == 1:
                print("只有一张图片，批量接口跳过。")
                continue

            print(f"[{group}] Testing /predict-category-batch with {[p.name for p in limited]} ...")
            files = [("images", (path.name, load_image_bytes(path), "image/jpeg")) for path in limited]
            batch_resp = client.post("/predict-category-batch", files=files)
            batch_resp.raise_for_status()
            print("Batch prediction:", batch_resp.json())

    print("\nAll tests completed successfully.")


if __name__ == "__main__":
    main()
