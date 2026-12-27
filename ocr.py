"""Find text lines on a page, then read each piece with the line model."""
import os, string
import cv2
import numpy as np
import onnxruntime as ort

CHARS = string.digits + string.ascii_letters + string.punctuation + " "
H, W = 32, 640
MAX_ASPECT = 40.0         # fits typical book lines in 1 crop for 640x32 (160 CTC steps)
_opts = ort.SessionOptions()
_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
_opts.intra_op_num_threads = min(10, os.cpu_count() or 8)
_opts.inter_op_num_threads = 1
_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
_opts.add_session_config_entry("session.set_denormal_as_zero", "1")
_sess = ort.InferenceSession(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ByteInk.onnx"),
                             sess_options=_opts, providers=["CPUExecutionProvider"])
_BATCH = 16


def prepare(gray):
    h, w = gray.shape
    nw = min(W, max(1, round(w * H / h)))
    a = cv2.resize(gray, (nw, H), interpolation=cv2.INTER_AREA if h > H else cv2.INTER_LINEAR)
    out = np.full((H, W), int(np.median(a[::4, ::4])), np.uint8)
    out[:, :nw] = a
    x = out.astype(np.float32) * (1.0 / 255.0)
    m = float(x.mean())
    s = float(x.std()) + 0.05
    x -= m
    x *= (1.0 / s)
    return x[None]


def read(crops):
    """Return [(text, confidence)] for grayscale crops."""
    out = []
    for i in range(0, len(crops), _BATCH):
        x = np.stack([prepare(c) for c in crops[i:i + _BATCH]])
        logits = _sess.run(None, {"image": x})[0]
        mx = logits.max(-1, keepdims=True)
        inv_sum_e = 1.0 / np.exp(logits - mx).sum(-1)
        ks = logits.argmax(-1)
        prev = np.zeros_like(ks)
        prev[:, 1:] = ks[:, :-1]
        keep = (ks != 0) & (ks != prev)
        for seq_k, seq_m, seq_p in zip(ks, keep, inv_sum_e):
            sel = seq_k[seq_m]
            if len(sel):
                text = "".join(CHARS[k - 1] for k in sel)
                conf = float(seq_p[seq_m].mean())
            else:
                text, conf = "", 0.0
            out.append((text, conf))
    return out


def binarize(gray):
    g = gray if np.median(gray) > 127 else 255 - gray
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 15)


def flatten(gray):
    """Make everything dark-on-light, including text inside dark banners and table headers."""
    if np.median(gray) < 128:
        gray = 255 - gray
    out = gray.copy()
    gh, gw = gray.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats((gray[::4, ::4] < 110).astype(np.uint8), 8)
    if n > 1:
        s = stats[1:]
        w, h, area = s[:, 2], s[:, 3], s[:, 4]
        mask = (w >= 25) & (h >= 6) & (area > 0.5 * w * h)
        for x, y, wi, hi, _ in s[mask]:
            x0, y0 = x * 4, y * 4
            x1, y1 = min(gw, (x + wi) * 4), min(gh, (y + hi) * 4)
            out[y0:y1, x0:x1] = 255 - gray[y0:y1, x0:x1]
    return out


def deskew(gray):
    s = min(1.0, 400 / max(gray.shape))
    b = binarize(cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    h, w = b.shape

    def rotate(img, a, **kw):
        ih, iw = img.shape
        return cv2.warpAffine(img, cv2.getRotationMatrix2D((iw / 2, ih / 2), a, 1), (iw, ih), **kw)

    def score(a):
        return np.var(rotate(b, a).sum(axis=1, dtype=np.float64))

    best = max(np.arange(-6, 6.1, 1.5), key=score)
    if abs(best) >= 1.0:
        best = max((best - 0.5, best, best + 0.5), key=score)
    if abs(best) < 0.5 or score(best) < score(0) * 1.05:
        return gray
    return rotate(gray, best, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def components(gray):
    """Character-sized boxes (x0, y0, x1, y1) and the typical character height."""
    ph, pw = gray.shape
    b = binarize(gray)
    rules = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, 80), np.uint8)) | \
        cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((90, 1), np.uint8))   # borders, underlines
    b = b & ~cv2.dilate(rules, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(b, 8)
    if n <= 1:
        return [], 0
    s = stats[1:]
    xs, ys, ws, hs, areas = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4]
    valid = (areas >= 4) & (hs <= ph * 0.2) & (ws <= pw * 0.6) & (ws <= 15 * hs) & (hs <= 15 * ws)
    if not np.any(valid):
        return [], 0
    xs, ys, ws, hs, areas = xs[valid], ys[valid], ws[valid], hs[valid], areas[valid]
    tall = hs[hs >= 6]
    med = float(np.median(tall)) if len(tall) else 10.0
    fill = areas / (ws * hs)
    # a tall, mostly empty shape is a frame or icon, and it would swallow the text inside it
    keep = (hs <= 8 * med) & ~((hs > 3.5 * med) & (fill < 0.2))
    xs, ys, ws, hs = xs[keep], ys[keep], ws[keep], hs[keep]
    boxes = list(zip(xs.tolist(), ys.tolist(), (xs + ws).tolist(), (ys + hs).tolist()))
    return boxes, med


def split(boxes, axis, min_gap):
    """Cut boxes into groups wherever there is an empty band along x (0) or y (1)."""
    boxes = sorted(boxes, key=lambda b: b[axis])
    groups, end = [[boxes[0]]], boxes[0][axis + 2]
    for b in boxes[1:]:
        if b[axis] - end > min_gap:
            groups.append([])
        groups[-1].append(b)
        end = max(end, b[axis + 2])
    return groups


def is_column(group, h):
    width = max(b[2] for b in group) - min(b[0] for b in group)
    return width > 10 * h and len(split(group, 1, 0)) >= 14


def blocks(boxes, h, depth=0):
    """Recursive XY cut: columns first, then paragraphs, in reading order."""
    if depth < 12:
        cols = split(boxes, 0, 2.0 * h)
        if len(cols) > 1 and all(is_column(c, h) for c in cols):
            return [b for c in cols for b in blocks(c, h, depth + 1)]
        rows = split(boxes, 1, 1.0 * h)
        if len(rows) > 1:
            return [b for r in rows for b in blocks(r, h, depth + 1)]
    return [boxes]


def lines_of(block, h):
    lines = []                                        # [y0, y1, boxes]
    for b in sorted((b for b in block if b[3] - b[1] >= 0.6 * h), key=lambda b: (b[1] + b[3]) / 2):
        cy = (b[1] + b[3]) / 2
        if lines and cy < lines[-1][1]:
            L = lines[-1]
            L[0], L[1] = min(L[0], b[1]), max(L[1], b[3])
            L[2].append(b)
        else:
            lines.append([b[1], b[3], [b]])
    for b in (b for b in block if b[3] - b[1] < 0.6 * h):   # dots, commas, dashes
        cy = (b[1] + b[3]) / 2
        near = min(lines, key=lambda L: abs(cy - (L[0] + L[1]) / 2), default=None)
        if near and near[0] - 0.6 * h < cy < near[1] + 0.6 * h:
            near[2].append(b)
    return lines


def union(boxes):
    return [int(min(b[0] for b in boxes)), int(min(b[1] for b in boxes)),
            int(max(b[2] for b in boxes)), int(max(b[3] for b in boxes))]


def chunks(line):
    """Cut a line at word gaps into pieces the model can read. Yields (spaces_before, box)."""
    y0, y1, boxes = line
    lh = max(1, y1 - y0)
    words, w_boxes = [], []
    for b in sorted(boxes):
        if words and b[0] - w_boxes[-1][2] <= 0.28 * lh:
            words[-1].append(b)
            wb = w_boxes[-1]
            wb[0], wb[1], wb[2], wb[3] = min(wb[0], b[0]), min(wb[1], b[1]), max(wb[2], b[2]), max(wb[3], b[3])
        else:
            words.append([b])
            w_boxes.append([b[0], b[1], b[2], b[3]])
    cur, cx0, cx1, spaces = [], 0, 0, 0
    for word, box in zip(words, w_boxes):
        units = [(word, box)] if box[2] - box[0] <= MAX_ASPECT * lh else [([b], b) for b in word]
        for i, (unit, u) in enumerate(units):
            gap = u[0] - cx1 if cur else 0
            if cur and (gap > 2.0 * lh or u[2] - cx0 > MAX_ASPECT * lh):
                yield spaces, union(cur)
                spaces = max(2, round(gap / (0.5 * lh))) if gap > 2.0 * lh else (1 if i == 0 else 0)
                cur = []
            if not cur:
                cx0, cx1 = u[0], u[2]
            else:
                cx0, cx1 = min(cx0, u[0]), max(cx1, u[2])
            cur += unit
    if cur:
        yield spaces, union(cur)


def process(gray):
    """Yield ("page", image, boxes) once, then ("line", {...}) as soon as each line is read."""
    gray = deskew(gray)
    flat = flatten(gray)
    boxes, h = components(flat)
    if not boxes:
        yield "page", gray, []
        return
    ph, pw = gray.shape
    jobs, crops = [], []
    for bi, block in enumerate(blocks(boxes, h)):
        for line in lines_of(block, h):
            parts = []
            for spaces, (x0, _, x1, _) in chunks(line):
                y0, y1 = line[0], line[1]
                px, py = max(2, int(0.15 * (y1 - y0))), max(1, int(0.1 * (y1 - y0)))
                crop = flat[max(0, y0 - py):min(ph, y1 + py), max(0, x0 - px):min(pw, x1 + px)]
                parts.append((spaces, len(crops), x0))
                crops.append(crop)
            if parts:
                box = union(line[2])
                jobs.append((bi, box, parts))
    yield "page", gray, [j[1] for j in jobs]
    block_left = {}
    for bi, box, _ in jobs:
        if bi not in block_left or box[0] < block_left[bi]:
            block_left[bi] = box[0]
    cw, start = None, 0
    while start < len(jobs):
        end, n = start, 0
        while end < len(jobs):
            c = len(jobs[end][2])
            if n > 0 and n + c > _BATCH:
                break
            n += c
            end += 1
        ids = [i for j in jobs[start:end] for _, i, _ in j[2]]
        results = dict(zip(ids, read([crops[i] for i in ids])))
        if cw is None:                                # character width, for column alignment
            widths = [crops[i].shape[1] / len(t) for i, (t, _) in results.items() if len(t) >= 4]
            if widths:
                cw = max(0.35 * h, min(0.75 * h, float(np.median(widths))))
        eff_cw = cw if cw is not None else 0.5 * h
        col_w = max(eff_cw, pw / 115)
        for k in range(start, end):
            bi, box, parts = jobs[k]
            text, confs = "", []
            base = block_left[bi]
            for spaces, i, x0 in parts:
                t, c = results[i]
                t = t.strip()
                if not t or c < 0.5:
                    continue
                dx = x0 - base
                col = max(0, round(dx / (eff_cw if not text and dx < 4 * h else col_w)))
                if not text:
                    text = " " * col + t
                elif spaces >= 2:
                    text = text.ljust(max(col, len(text) + 2)) + t
                else:
                    text += " " * spaces + t
                confs.append(c)
            if text:
                yield "line", {"id": k, "block": bi, "text": text, "conf": round(min(confs), 3)}
        start = end
