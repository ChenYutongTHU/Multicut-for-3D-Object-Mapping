"""Stage 0: the input (a video, optionally a time range, or a folder of photos) -> numbered JPEG frames.

Every later stage reads these JPEGs, never the video: the frames written here are the frames the pipeline sees.
Frames at `fps` between `start` and `end` (seconds), picked by rounding, written as JPEG quality 95 at native resolution.
"""
import json
import os

import cv2


def _seconds(t):
    """'mm:ss', 'hh:mm:ss', or a number of seconds -> float seconds (None stays None)."""
    if t is None or isinstance(t, (int, float)):
        return t
    s = 0.0
    for part in str(t).split(':'):
        s = s * 60 + float(part)
    return s


def extract_frames(src, out_dir, fps=3.0, start=None, end=None):
    """Write <out_dir>/images/000000.jpg ... and <out_dir>/frames.json; returns the number of frames.
    src: a video file (sampled at `fps` in [start, end]) or a folder of images (all of them, sorted by name)."""
    img_dir = os.path.join(out_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)
    origin = {}
    if os.path.isdir(src):
        names = sorted(f for f in os.listdir(src) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
        assert names, f'no images in {src}'
        for k, name in enumerate(names):
            img = cv2.imread(os.path.join(src, name))
            cv2.imwrite(os.path.join(img_dir, f'{k:06d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            origin[f'{k:06d}'] = name
    else:
        cap = cv2.VideoCapture(src)
        assert cap.isOpened(), f'cannot open {src}'
        vfps = cap.get(cv2.CAP_PROP_FPS)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        t0 = _seconds(start) or 0.0
        t1 = _seconds(end) if end is not None else (n_total - 1) / vfps
        f0, f1 = int(round(t0 * vfps)), int(round(t1 * vfps))
        n = int((t1 - t0) * fps) + 1
        want = sorted({min(f1, int(round(f0 + i * vfps / fps))) for i in range(n)})
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        k, fi = 0, f0
        while fi <= want[-1]:
            ok, img = cap.read()
            assert ok, f'{src}: read failed at frame {fi}'
            if fi in want:
                cv2.imwrite(os.path.join(img_dir, f'{k:06d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                origin[f'{k:06d}'] = f'{os.path.basename(src)}@{fi}@{fi / vfps:.2f}s'
                k += 1
            fi += 1
        cap.release()
    json.dump({'source': os.path.realpath(src), 'fps': fps, 'frames': origin}, open(os.path.join(out_dir, 'frames.json'), 'w'), indent=1)
    return len(origin)


def read_frames(out_dir, ids=None):
    """The frames written by extract_frames, as RGB uint8 (H, W, 3) arrays, in the order of `ids` (default: all)."""
    img_dir = os.path.join(out_dir, 'images')
    if ids is None:
        ids = list(range(len(os.listdir(img_dir))))
    out = []
    for i in ids:
        img = cv2.imread(os.path.join(img_dir, f'{int(i):06d}.jpg'))
        assert img is not None, f'missing frame {i} in {img_dir}'
        out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return out
