import base64, json, os, time
import cv2
import numpy as np
from flask import Flask, Response, abort, request, send_from_directory

from ocr import process

PUBLIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public")
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = int(4.5 * 1024 * 1024)
app.config["PROPAGATE_EXCEPTIONS"] = False

_BLOCKED_FRAGMENTS = (".onnx", ".py", ".pyc", "requirements.txt", "readme", ".git", ".env")


@app.before_request
def block_sensitive_paths():
    path = request.path.lower()
    if any(frag in path for frag in _BLOCKED_FRAGMENTS):
        abort(404)


@app.after_request
def add_security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


@app.errorhandler(404)
def not_found(_e):
    return {"error": "Not found."}, 404


@app.errorhandler(500)
def server_error(_e):
    return {"error": "Internal server error."}, 500


@app.get("/")
def index():
    return send_from_directory(PUBLIC, "index.html")


@app.get("/health")
def health():
    return {"ok": True}, 200


@app.post("/ocr")
def ocr():
    """One page image in, newline-delimited JSON out, streamed."""
    gray = cv2.imdecode(np.frombuffer(request.get_data(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size > 8_000_000:
        return {"error": "That page could not be read as an image."}, 400

    def stream():
        t0 = time.perf_counter()
        line_count = 0
        try:
            for event in process(gray):
                if event[0] == "page":
                    _, page, boxes = event
                    msg = {"type": "page", "width": page.shape[1], "height": page.shape[0], "boxes": boxes}
                    if page is not gray:
                        jpg = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
                        msg["image"] = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
                else:
                    line_count += 1
                    msg = {"type": "line", **event[1]}
                yield json.dumps(msg) + "\n"
            yield '{"type": "done"}\n'
            app.logger.info("OCR_PAGE lines=%d elapsed=%.3fs", line_count, time.perf_counter() - t0)
        except Exception:
            app.logger.exception("ocr failed")
            yield '{"type": "error", "error": "Reading this page failed."}\n'

    return Response(stream(), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    app.run(host=host, port=port)
