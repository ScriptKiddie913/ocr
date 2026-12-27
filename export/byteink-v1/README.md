---
language:
- en
library_name: onnxruntime
pipeline_tag: image-to-text
tags:
- ocr
- onnx
- int8
- ctc
- cpu
license: mit
---

# ByteInk V1

**ByteInk V1** is a lightweight (`4.83 MB`), INT8-quantized ONNX line-recognition OCR model for printed English text, packaged for fast CPU and cross-platform inference.

## What's Inside `byteink_v1.onnx`

- **Self-contained preprocessing**: Accepts raw `uint8` grayscale pixels (`[batch, 1, 32, 320]`) and performs per-image mean/std normalization inside the ONNX graph.
- **Self-contained CTC argmax + confidence**: Outputs decoded class IDs (`tokens`: `int64 [batch, 80]`) and per-step probabilities (`probs`: `float32 [batch, 80]`) directly—no `(batch, 80, 96)` logit tensor overhead.
- **Embedded metadata**: `charset`, `ctc_blank_id`, `input_height`, `input_width`, and `version` are stored directly in the model's `custom_metadata_map`.

## Benchmarks (CPU-only, `CPUExecutionProvider`)

Evaluated on a 295-page printed English novel (`kinatos_novel_final.pdf`, `108,829` words):
- **Speed**: `0.90s` avg/page (`1.27s` max/page) server-side OCR
- **Word volume captured**: `99.31%` (`108,082 / 108,829` words)
- **Exact word recall**: `92.45%` (`100,611 / 108,829` words)

## Quick Start (Python)

```bash
pip install onnxruntime opencv-python-headless numpy
```

```python
import cv2
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("byteink_v1.onnx", providers=["CPUExecutionProvider"])
charset = sess.get_modelmeta().custom_metadata_map["charset"]

gray = cv2.imread("line_crop.png", cv2.IMREAD_GRAYSCALE)
h, w = gray.shape
nw = min(320, max(1, round(w * 32 / h)))
resized = cv2.resize(gray, (nw, 32), interpolation=cv2.INTER_AREA if h > 32 else cv2.INTER_LINEAR)
pixels = np.full((1, 1, 32, 320), int(np.median(resized[::4, ::4])), np.uint8)
pixels[0, 0, :, :nw] = resized

tokens, probs = sess.run(None, {"pixels": pixels})
prev, out = 0, []
for k in tokens[0]:
    if k and k != prev:
        out.append(charset[k - 1])
    prev = int(k)
print("".join(out))
```

## Files

- `byteink_v1.onnx` — Self-contained INT8 ONNX model (`4.83 MB`)
- `config.json` — Input/output schema and character map
- `infer.py` — Minimal standalone inference script
