# AI-CLS API 文档

本服务提供基于 FastAPI 的校园失物识别接口，所有响应以 JSON 返回。默认服务地址为 `http://127.0.0.1:5101`。

## 公共说明

- Content-Type：所有上传接口均使用 `multipart/form-data`。
- 返回字段中的 `confidence` 为归一化后的置信度 (0~1)。
- 当前支持的标签列表详见 `README.md` 或根目录 `labels.json`。

---

## GET /health

健康检查接口。

- **请求参数**：无
- **成功响应**：

```json
{
  "status": "ok"
}
```

- **错误码**：无

---

## POST /predict-category

单张图片识别，返回前三个预测标签。

- **请求字段**：
  - `image`：上传的图像文件（建议 jpg/png/webp）。

- **成功响应**：

```json
{
  "filename": "obj1.jpg",
  "top3": [
    {"label": "water bottle or thermos", "confidence": 0.82},
    {"label": "notebook or campus card", "confidence": 0.12},
    {"label": "keyboard", "confidence": 0.06}
  ]
}
```

- **错误响应**：
  - 400：未上传图片、图片为空或文件类型不是图像。
  - 500：模型推理失败（模型文件缺失、依赖未安装等）。

---

## POST /predict-category-batch

批量识别接口，一次支持 1～3 张图片。

- **请求字段**：
  - `images`：图像文件数组。

- **成功响应**：

```json
{
  "results": [
    {
      "filename": "obj1-p1.jpg",
      "top3": [
        {"label": "water bottle or thermos", "confidence": 1.0}
      ]
    },
    {
      "filename": "obj1-p2.jpg",
      "top3": [
        {"label": "water bottle or thermos", "confidence": 0.48},
        {"label": "notebook or campus card", "confidence": 0.29},
        {"label": "keyboard", "confidence": 0.23}
      ]
    }
  ]
}
```

- **错误响应**：
  - 400：未上传图片、图片为空或超过 3 张。
  - 500：模型推理失败。

---

## 错误示例

```json
{
  "detail": "No images uploaded"
}
```

## 注意事项

- 模型权重文件需放在 `models/yolov8s.pt`。
- 若想调整标签集合，可修改 `labels.json`，保持键为 YOLO 类别 ID（整型或字符串数字），值为最终对外展示的标签名。
- 生产部署时建议在前面加反向代理（如 Nginx）并配置认证/鉴权。
