"""Minimal standalone inference for ByteInk V1 (ONNX)."""
import cv2
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("byteink_v1.onnx", providers=["CPUExecutionProvider"])
charset = sess.get_modelmeta().custom_metadata_map["charset"]


def read_line(gray_crop: np.ndarray) -> tuple[str, float]:
    h, w = gray_crop.shape
    nw = min(320, max(1, round(w * 32 / h)))
    resized = cv2.resize(gray_crop, (nw, 32), interpolation=cv2.INTER_AREA if h > 32 else cv2.INTER_LINEAR)
    pixels = np.full((1, 1, 32, 320), int(np.median(resized[::4, ::4])), np.uint8)
    pixels[0, 0, :, :nw] = resized

    tokens, probs = sess.run(None, {"pixels": pixels})
    prev, text, confs = 0, [], []
    for t, k in enumerate(tokens[0]):
        if k and k != prev:
            text.append(charset[k - 1])
            confs.append(float(probs[0, t]))
        prev = int(k)
    return "".join(text), float(np.mean(confs)) if confs else 0.0


if __name__ == "__main__":
    import sys
    img = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
    text, conf = read_line(img)
    print(f"{text}  (conf={conf:.3f})")
