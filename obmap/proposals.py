"""Stage 2: per-frame 2D object proposals = Gemma 4 boxes (a local vLLM server, or a hosted API with --gemma-api) -> one
SAM 3 mask per box. Without --categories, Gemma first proposes the categories itself (propose_categories).

Gemma 4 31B is asked once per frame for every category (one query per frame), with the category definitions in the
prompt; temperature 1.0, thinking off, seed 42 for the first attempt. An answer is kept if it parses as a JSON list of
boxes with at least one box of a queried category (or is an empty list); otherwise the frame is asked again with the
next seed, up to `max_attempts` times, and then left empty. SAM 3 gets each box plus the box's own description as its
text prompt, keeps the candidate with the best score x IoU with the box, and the mask is cut to the box.

Output:
  boxes  = {'boxes_by_frame': {frame: [{label, 2dbox [x0,y0,x1,y1] in [0,1], description, obs_id_in_category}]},
            'boxes_by_category': {label: [{frame_id, 2dbox, obs_id_in_category, description}]}}
  masks  = {frame: [{label, 2dbox, obs_id_in_category, sam3_masks (M,2) mask pixels as normalised (x, y), sam3_scores,
                     area_ratio, box_clip}]}
"""
import base64
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

logger = logging.getLogger(__name__)
PROMPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prompts', 'gemma_boxes_defs.txt')


# ================================================================================================= categories / prompt
def definitions_text(categories):
    """One line per category for the prompt's {definitions} slot. categories: [{name, definition, instance_rule, exclude}]."""
    lines = []
    for c in categories:
        line = f"- {c['name']}: {c.get('definition', '')}".rstrip()
        if c.get('instance_rule'):
            line += f" One object: {c['instance_rule']}"
        if c.get('exclude'):
            line += f" Exclude: {'; '.join(c['exclude'])}."
        lines.append(line)
    return '\n'.join(lines)


def build_prompt(categories):
    names = [c['name'] for c in categories]
    text = open(PROMPT, encoding='utf-8').read()
    return text.replace('{definitions}', definitions_text(categories)).replace('{queries}', ', '.join(names))


# ===================================================================================================== answer parsing
def _parse_json_array(text):
    """The first JSON array of a (possibly markdown-fenced) string, or None."""
    m = re.search(r"```json\s*(\[[\s\S]*?\])\s*```", text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    m = re.search(r"(\[[\s\S]*\])", text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return None


def parse_boxes(text):
    """Gemma's answer -> [{label, box_2d, description, view_type}] (None if no JSON array). Non-dict items are skipped."""
    res = _parse_json_array(text)
    if res is None:
        return None
    res = res if isinstance(res, list) else [res]
    return [{'label': d.get('category_hint') or d.get('label'), 'box_2d': d.get('box_2d'),
             'description': d.get('description') or d.get('object_description'), 'view_type': d.get('view_type')}
            for d in res if isinstance(d, dict)]


def _aliases(category):
    cat = category.strip().lower()
    head = re.sub(r"\s*\(.*?\)", "", cat).strip()
    parts = [head] + re.findall(r"\((.*?)\)", cat)
    return {a.strip() for part in parts for a in re.split(r"\s+or\s+|,|/", part) if a.strip()} | {head}


def match_label(label, names):
    """Exact (case-insensitive) match, else a unique alias match ("container (box or bin)" -> box, bin), else the unique
    category contained in the label; None if ambiguous or unknown."""
    lab = label.strip().lower()
    for c in names:
        if lab == c.strip().lower():
            return c
    hits = [c for c in names if lab in _aliases(c)]
    if len(hits) == 1:
        return hits[0]
    within = [c for c in names if c.strip().lower() in lab]
    return within[0] if len(within) == 1 else None


def is_valid(dets, names):
    """An empty list, or every box_2d is 4 numbers and at least one box has a label of a queried category."""
    if dets == []:
        return True
    if dets is None:
        return False
    ok = False
    for d in dets:
        b = d.get('box_2d')
        if b is not None:
            if not isinstance(b, list) or len(b) != 4:
                return False
            if isinstance(d.get('label'), str) and d['label'].strip() and match_label(d['label'], names) is not None:
                ok = True
            if not all(isinstance(e, (int, float)) for e in b):
                return False
    return ok


# ============================================================================================= Gemma (vLLM or hosted API)
# Two backends, both OpenAI-compatible chat completions:
#   vllm -- a local vLLM server (scripts/serve_gemma.sh) at cfg.vllm_urls: the paper's setting (~280 visual tokens/image)
#   api  -- a hosted API (run.py --gemma-api; default: Google's Gemini API, which serves Gemma 4 31B, free tier with a key
#           from https://aistudio.google.com/apikey) at cfg.api.base_url, the key read from the env var cfg.api.key_env.
#           The hosted model's image resolution is the provider's, so the boxes can differ from the vLLM ones.
_UNSUPPORTED = set()   # request fields the API rejected once (e.g. 'seed'); not sent again


def is_api(cfg):
    return cfg.get('backend', 'vllm') == 'api'


def endpoints(cfg):
    """The base URLs requests are spread over."""
    return [cfg.api.base_url] if is_api(cfg) else list(cfg.vllm_urls)


def num_workers(cfg):
    """Requests in flight (a hosted API.s free tier allows few per minute)."""
    return cfg.api.num_workers if is_api(cfg) else cfg.num_workers


def api_key(cfg):
    key = os.environ.get(cfg.api.key_env, '').strip()
    if not key:
        raise RuntimeError(f'--gemma-api: set the environment variable {cfg.api.key_env} to your API key '
                           '(Gemini API: https://aistudio.google.com/apikey)')
    return key


def _ask(cfg, url, text, jpeg_bytes, seed):
    """One chat completion: [text, image] (image optional), temperature, seed, thinking off. -> (answer text,
    finish_reason: 'length' when the answer hit max_tokens, i.e. was cut off)."""
    import requests
    content = [{'type': 'text', 'text': text}]
    if jpeg_bytes is not None:
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg_bytes).decode()}})
    api = is_api(cfg)
    body = {'model': cfg.api.model if api else cfg.model, 'messages': [{'role': 'user', 'content': content}],
            'temperature': cfg.temperature, 'seed': seed, 'max_tokens': cfg.max_tokens}
    headers = {}
    if api:
        headers['Authorization'] = f'Bearer {api_key(cfg)}'
    else:
        body['chat_template_kwargs'] = {'enable_thinking': False}
    retries = cfg.api.http_retries if api else cfg.http_retries
    for retry in range(retries):
        for k in _UNSUPPORTED:
            body.pop(k, None)
        try:
            r = requests.post(f"{url.rstrip('/')}/chat/completions", json=body, headers=headers, timeout=cfg.timeout)
            if api and r.status_code == 400 and 'seed' in body and 'seed' in r.text.lower():
                logger.warning('the API does not take a seed: requests are sent without one (answers are not reproducible)')
                _UNSUPPORTED.add('seed')
                continue
            if r.status_code in (429, 500, 502, 503, 504):   # rate limit (free tier) / overloaded: wait and retry
                wait = float(r.headers.get('Retry-After') or min(10 * (retry + 1), 60))
                if retry == retries - 1:
                    r.raise_for_status()
                logger.warning('Gemma %s: HTTP %d, retrying in %.0f s', 'API' if api else 'vLLM', r.status_code, wait)
                time.sleep(wait)
                continue
            if r.status_code in (401, 403):
                raise RuntimeError(f'Gemma API: HTTP {r.status_code} (is the key in {cfg.api.key_env} valid?): {r.text[:300]}')
            r.raise_for_status()
            ch = r.json()['choices'][0]
            return (ch.get('message') or {}).get('content') or '', ch.get('finish_reason')
        except RuntimeError:
            raise
        except Exception as e:   # connection errors while the server warms up
            if retry == retries - 1:
                raise
            logger.warning('Gemma request failed (%s), retrying', e)
            time.sleep(min(5 * (retry + 1), 30))
    raise RuntimeError(f'Gemma: no answer after {retries} requests')


def _ask_until_valid(cfg, url, prompt, jpeg, names, stop_on_cut=False):
    """Ask with seeds 42, 43, ... until the answer is valid (is_valid). -> (last answer text, detections or None, cut).
    stop_on_cut (proposals.split): an answer cut off at max_tokens is returned at once (cut=True, detections None):
    another seed hits the same limit on a crowded image, the caller splits the image instead."""
    text = None
    for attempt in range(cfg.max_attempts):
        text, finish = _ask(cfg, url, prompt, jpeg, seed=42 + attempt)
        if stop_on_cut and finish == 'length':
            return text, None, True
        dets = parse_boxes(text) if text else None
        if is_valid(dets, names):
            return text, dets, False
        if text and not any(ch in text for ch in '[{'):   # a plain-text answer ("no objects"): no retry
            break
    return text, None, False


def salvage_boxes(text):
    """The complete detections of an answer cut off mid-array (proposals.split at its depth limit)."""
    i = (text or '').find('[')
    if i < 0:
        return None
    dec, out, j = json.JSONDecoder(), [], i + 1
    while True:
        k = text.find('{', j)
        if k < 0:
            break
        try:
            d, j = dec.raw_decode(text, k)
        except json.JSONDecodeError:
            break
        if isinstance(d, dict):
            out.append({'label': d.get('category_hint') or d.get('label'), 'box_2d': d.get('box_2d'),
                        'description': d.get('description') or d.get('object_description'), 'view_type': d.get('view_type')})
    return out


def _detections(dets, names):
    """Gemma's detections -> [(category, [x0, y0, x1, y1] in [0, 1] of the image asked, description)]: queried
    categories, direct views and well-formed boxes only."""
    out = []
    for d in dets or []:
        cat = match_label(str(d.get('label') or ''), names)
        b = d.get('box_2d', [])
        if cat is None or (d.get('view_type') or 'direct') != 'direct' or not isinstance(b, list) or len(b) != 4:
            continue
        ymin, xmin, ymax, xmax = b
        out.append((cat, [xmin / 1000, ymin / 1000, xmax / 1000, ymax / 1000], d.get('description', '')))
    return out


def _index(boxes_by_frame):
    """The boxes dict (module docstring) from per-frame box lists: obs_id_in_category numbered per category in frame
    order, boxes_by_category built from them."""
    out = {'boxes_by_category': {}, 'boxes_by_frame': {}}
    for f in sorted(boxes_by_frame):
        out['boxes_by_frame'][f] = []
        for b in boxes_by_frame[f]:
            per_cat = out['boxes_by_category'].setdefault(b['label'], [])
            b = {**b, 'obs_id_in_category': len(per_cat)}
            per_cat.append({'frame_id': f, '2dbox': b['2dbox'], 'obs_id_in_category': b['obs_id_in_category'],
                            'description': b['description']})
            out['boxes_by_frame'][f].append(b)
    return out


def gemma_boxes(frame_paths, categories, cfg, frames=None, scfg=None):
    """Ask Gemma for every frame (cfg.num_workers in flight). frame_paths: JPEG files, frame id = list position.
    scfg (proposals.split, enabled): a frame whose answer is cut off at max_tokens is asked again in two halves
    (split_ask; needs frames, RGB uint8 arrays by frame id). -> boxes dict (module docstring), the raw answers per frame
    (for debugging) and the split log (one entry per region asked, [] without split)."""
    names = [c['name'] for c in categories]
    prompt = build_prompt(categories)
    urls = endpoints(cfg)
    split = scfg is not None and scfg.get('enabled', False)

    def frame_answer(job):
        f, path = job
        text, dets, cut = _ask_until_valid(cfg, urls[f % len(urls)], prompt, open(path, 'rb').read(), names, stop_on_cut=split)
        if cut:
            H, W = frames[f].shape[:2]
            log = []
            boxes = split_ask(cfg, scfg, urls[f % len(urls)], prompt, names, frames[f], (0, 0, W, H), 1, log, f)
            logger.info('frame %d: answer cut off at max_tokens, split into %d regions -> %d boxes', f,
                        sum(1 for e in log if not e['cut']), len(boxes))
            boxes = requery_few(cfg, scfg, urls[f % len(urls)], categories, names, path, boxes, log, f)
            return f, text, boxes, log
        if dets is None:
            logger.warning('frame %d: no valid answer, left empty', f)
        return f, text, [{'label': cat, '2dbox': box, 'description': desc} for cat, box, desc in _detections(dets, names)], []

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=num_workers(cfg)) as pool:
        answers = list(pool.map(frame_answer, enumerate(frame_paths)))
    logger.info('Gemma: %d frames in %.0f s', len(frame_paths), time.time() - t0)
    by_frame = {f: boxes for f, _, boxes, _ in answers if boxes}
    return _index(by_frame), {f: t for f, t, _, _ in answers}, [e for *_, log in answers for e in log]


def requery_few(cfg, scfg, url, categories, names, path, boxes, log, f):
    """After a split: the classes with fewer than scfg.requery_below boxes over all the regions (large objects such as
    tables, which a cut is likely to cross; 0 included) are asked again on the whole frame, with a prompt naming only
    them (a short answer: no cut-off). Its boxes replace the regions' boxes of those classes; if it is cut off as well,
    the regions' boxes are kept."""
    thr = scfg.get('requery_below', 0)
    if not thr:
        return boxes
    count = {n: sum(1 for b in boxes if b['label'] == n) for n in names}
    few = [n for n in names if count[n] < thr]
    if not few:
        return boxes
    sub = [c for c in categories if c['name'] in few]
    text, dets, cut = _ask_until_valid(cfg, url, build_prompt(sub), open(path, 'rb').read(), few, stop_on_cut=True)
    log.append({'frame': f, 'region': 'whole frame', 'requery': few, 'depth': 0, 'cut': bool(cut), 'answer': text})
    if cut or dets is None:
        logger.warning('frame %d: re-asking %s on the whole frame failed (cut %s), the split boxes are kept', f, few, cut)
        return boxes
    new = [{'label': cat, '2dbox': box, 'description': desc} for cat, box, desc in _detections(dets, few)]
    logger.info('frame %d: classes %s re-asked on the whole frame: %s split boxes -> %d', f, few,
                sum(count[n] for n in few), len(new))
    return [b for b in boxes if b['label'] not in few] + new


def split_ask(cfg, scfg, url, prompt, names, frame, region, depth, log, f):
    """proposals.split: ask Gemma on the two halves of region (pixels X0, Y0, X1, Y1 of the frame), cut across its longer
    side with scfg.overlap (fraction of that side) shared, each crop at full resolution. A half whose answer is cut off
    again is split again up to scfg.max_depth; at the limit its complete detections are kept (salvage_boxes). Each half
    keeps the boxes whose centre is on its side of the cut, then boxes repeating one of the other half (IoU > 0.5) are
    dropped; an object across the cut, returned as one piece by each half (same label, both touching the cut,
    overlapping along it), becomes one box over both pieces. Boxes keep their crop ('zoom_crop', as zoom_split: the half,
    or the whole region for a fused box) so SAM 3 segments them on it.
    -> [{label, 2dbox in the frame's [0, 1], description, zoom_crop}]"""
    import cv2
    H, W = frame.shape[:2]
    X0, Y0, X1, Y1 = region
    horiz = (X1 - X0) >= (Y1 - Y0)                          # cut the longer side: left | right, or top / bottom
    L = (X1 - X0) if horiz else (Y1 - Y0)
    mid = (X0 if horiz else Y0) + L / 2
    ov = scfg.overlap * L / 2
    halves = [(X0, Y0, int(round(mid + ov)), Y1), (int(round(mid - ov)), Y0, X1, Y1)] if horiz else \
             [(X0, Y0, X1, int(round(mid + ov))), (X0, int(round(mid - ov)), X1, Y1)]
    kept = []
    for side, (a0, b0, a1, b1) in enumerate(halves):
        _, jpeg = cv2.imencode('.jpg', cv2.cvtColor(frame[b0:b1, a0:a1], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        text, dets, cut = _ask_until_valid(cfg, url, prompt, jpeg.tobytes(), names, stop_on_cut=True)
        log.append({'frame': f, 'region': [a0, b0, a1, b1], 'depth': depth, 'cut': bool(cut), 'answer': text})
        if cut and depth < scfg.max_depth:
            boxes = split_ask(cfg, scfg, url, prompt, names, frame, (a0, b0, a1, b1), depth + 1, log, f)
        else:
            if cut:
                dets = salvage_boxes(text)
                logger.warning('frame %d: region %s still cut off at depth %d, kept its %d complete boxes', f,
                               [a0, b0, a1, b1], depth, len(dets or []))
            boxes = [{'label': cat, 'description': desc, 'zoom_crop': [a0, b0, a1, b1],
                      '2dbox': [round(v, 5) for v in ((a0 + c0 * (a1 - a0)) / W, (b0 + d0 * (b1 - b0)) / H,
                                                      (a0 + c1 * (a1 - a0)) / W, (b0 + d1 * (b1 - b0)) / H)]}
                     for cat, (c0, d0, c1, d1), desc in _detections(dets, names)]
        kept.append(boxes)
    # an object across the cut (a long counter) comes back as two pieces, each touching the cut from its side: fuse
    # them (same label, overlapping along the cut) into one box, segmented on the whole region (zoom_crop = region)
    lo_edge, hi_edge = halves[0][2 if horiz else 3], halves[1][0 if horiz else 1]   # the cut edges of the 2 halves (px)
    S = W if horiz else H
    def touches(b, side):
        v = b['2dbox'][2 if horiz else 3] * S if side == 0 else b['2dbox'][0 if horiz else 1] * S
        return v >= lo_edge - 0.005 * S if side == 0 else v <= hi_edge + 0.005 * S
    def along(b):                                       # the box's extent along the cut
        return (b['2dbox'][1], b['2dbox'][3]) if horiz else (b['2dbox'][0], b['2dbox'][2])
    def overlap(a, b):
        (a0, a1), (b0, b1) = along(a), along(b)
        return max(0.0, min(a1, b1) - max(a0, b0)) / max(1e-9, min(a1 - a0, b1 - b0))
    fused, used0, used1 = [], set(), set()
    for i, a in enumerate(kept[0]):
        if not touches(a, 0):
            continue
        cand = [(overlap(a, b), j) for j, b in enumerate(kept[1]) if j not in used1 and b['label'] == a['label'] and touches(b, 1)]
        cand = [c for c in cand if c[0] > 0.5]
        if cand:
            j = max(cand)[1]; b = kept[1][j]; used0.add(i); used1.add(j)
            u = [min(a['2dbox'][0], b['2dbox'][0]), min(a['2dbox'][1], b['2dbox'][1]),
                 max(a['2dbox'][2], b['2dbox'][2]), max(a['2dbox'][3], b['2dbox'][3])]
            fused.append({'label': a['label'], 'description': a['description'], '2dbox': [round(v, 5) for v in u],
                          'zoom_crop': list(region)})
    halves_kept = []
    for side in (0, 1):
        used = used0 if side == 0 else used1
        rest = [b for k, b in enumerate(kept[side]) if k not in used]
        c = [((b['2dbox'][0] + b['2dbox'][2]) / 2 * W) if horiz else ((b['2dbox'][1] + b['2dbox'][3]) / 2 * H) for b in rest]
        halves_kept.append([b for b, cc in zip(rest, c) if (cc < mid) == (side == 0)])
    out = fused + list(halves_kept[0])
    for b in halves_kept[1]:
        if not any(o['label'] == b['label'] and _iou(o['2dbox'], b['2dbox']) > 0.5 for o in out):
            out.append(b)
    if fused:
        logger.info('frame %d: %d object(s) across the cut of region %s fused', f, len(fused), list(region))
    return out


# ===================================================================================================== zoom (optional)
def zoom_split(frames, boxes, categories, cfg, zcfg):
    """Second Gemma pass on small boxes (proposals.zoom; README "Small, crowded objects"). Gemma sees a frame at ~280
    visual tokens, so small objects that touch (boats far away) can share one box. Each box covering less than
    zcfg.area_thr of the frame is asked again on a square crop of the full-resolution frame (zcfg.zoom x the box's
    longer side, at least zcfg.min_crop of the frame width); the crop's boxes of the same category whose centre lies
    inside the original box, and that do not repeat another box of the frame (IoU > 0.5), replace it if there are >= 2
    of them. Split boxes keep their crop ('zoom_crop', pixels) so SAM 3 segments them on it.
    frames: RGB uint8 arrays by frame id. -> (boxes dict, log: one entry per small box)."""
    import cv2
    names = [c['name'] for c in categories]
    prompt = build_prompt(categories)
    urls = endpoints(cfg)
    H, W = frames[0].shape[:2]
    jobs = []
    for f, frame_boxes in boxes['boxes_by_frame'].items():
        for j, b in enumerate(frame_boxes):
            x0, y0, x1, y1 = b['2dbox']
            if (x1 - x0) * (y1 - y0) < zcfg.area_thr:
                s = min(max(zcfg.zoom * max((x1 - x0) * W, (y1 - y0) * H), zcfg.min_crop * W), W, H)
                cx, cy = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
                X0, Y0 = int(round(min(max(cx - s / 2, 0), W - s))), int(round(min(max(cy - s / 2, 0), H - s)))
                jobs.append((f, j, [X0, Y0, X0 + int(round(s)), Y0 + int(round(s))]))

    def crop_answer(job):
        f, j, (X0, Y0, X1, Y1) = job
        _, jpeg = cv2.imencode('.jpg', cv2.cvtColor(frames[f][Y0:Y1, X0:X1], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return job, _ask_until_valid(cfg, urls[(f + j) % len(urls)], prompt, jpeg.tobytes(), names)[:2]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=num_workers(cfg)) as pool:
        answers = list(pool.map(crop_answer, jobs))
    splits, log = {}, []
    for (f, j, crop), (text, dets) in answers:
        X0, Y0, X1, Y1 = crop
        orig = boxes['boxes_by_frame'][f][j]; ob = orig['2dbox']
        subs = []
        for cat, (a0, b0, a1, b1), desc in _detections(dets, names):
            nb = [round(v, 5) for v in ((X0 + a0 * (X1 - X0)) / W, (Y0 + b0 * (Y1 - Y0)) / H,
                                        (X0 + a1 * (X1 - X0)) / W, (Y0 + b1 * (Y1 - Y0)) / H)]
            cx, cy = (nb[0] + nb[2]) / 2, (nb[1] + nb[3]) / 2
            if cat == orig['label'] and ob[0] <= cx <= ob[2] and ob[1] <= cy <= ob[3] and \
                    not any(k != j and _iou(nb, o['2dbox']) > 0.5 for k, o in enumerate(boxes['boxes_by_frame'][f])):
                subs.append({'label': cat, '2dbox': nb, 'description': desc, 'zoom_crop': crop})
        if len(subs) >= 2:
            splits[(f, j)] = subs
        log.append({'frame': f, 'box': j, '2dbox': ob, 'crop': crop, 'split': [s['2dbox'] for s in subs] if len(subs) >= 2 else [],
                    'answer': text})
    by_frame = {f: [b for j, box in enumerate(frame_boxes) for b in splits.get((f, j), [box])]
                for f, frame_boxes in boxes['boxes_by_frame'].items()}
    logger.info('zoom: %d small boxes of %d re-asked on crops in %.0f s, %d split into %d', len(jobs),
                sum(len(v) for v in boxes['boxes_by_frame'].values()), time.time() - t0, len(splits),
                sum(len(v) for v in splits.values()))
    return _index(by_frame), log


# ====================================================================================== category proposal (no --categories)
def _norm_name(name):
    n = re.sub(r'[^a-z0-9 \-]', '', str(name).strip().lower())
    n = re.sub(r'\s+', ' ', n).strip()
    return n[:-1] if len(n) > 3 and n.endswith('s') and not n.endswith(('ss', 'us', 'is')) else n   # cows -> cow (rough)


def propose_categories(frame_paths, cfg, ccfg, out_dir=None):
    """run.py without --categories: Gemma proposes the categories itself.

    ccfg.num_frames frames, evenly spread over the video, are asked one by one (one image per request: the vLLM server
    takes one) for the dominant countable, detectable categories they show (prompts/gemma_categories_frame.txt); a
    text-only request then merges the per-frame lists (with how many frames named each category) into at most
    ccfg.max_categories categories with a definition and an instance rule (prompts/gemma_categories_merge.txt). If the
    merge fails, the categories named in the most frames are taken as they are.
    -> [{name, definition, instance_rule}] (the --categories format); out_dir/categories_proposal.json keeps the answers."""
    K, M = int(ccfg.num_frames), int(ccfg.max_categories)
    idx = sorted({int(round(i)) for i in np.linspace(0, len(frame_paths) - 1, min(K, len(frame_paths)))})
    prompt_dir = os.path.dirname(PROMPT)
    frame_prompt = open(os.path.join(prompt_dir, 'gemma_categories_frame.txt')).read().replace('{max_categories}', str(M))
    urls = endpoints(cfg)

    def frame_answer(job):
        k, f = job
        jpeg = open(frame_paths[f], 'rb').read()
        for attempt in range(cfg.max_attempts):
            text, _ = _ask(cfg, urls[k % len(urls)], frame_prompt, jpeg, seed=42 + attempt)
            res = _parse_json_array(text or '')
            if isinstance(res, list):
                return f, text, [d for d in res if isinstance(d, dict) and str(d.get('name') or '').strip()][:M]
        return f, text, []

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=num_workers(cfg)) as pool:
        per_frame = list(pool.map(frame_answer, enumerate(idx)))
    seen = {}   # normalised name -> {'name': first spelling, 'frames': n, 'counts': [...]}
    for _, _, cats in per_frame:
        for key, d in {_norm_name(d['name']): d for d in cats}.items():
            e = seen.setdefault(key, {'name': str(d['name']).strip(), 'frames': 0, 'counts': []})
            e['frames'] += 1
            if isinstance(d.get('count'), (int, float)):
                e['counts'].append(int(d['count']))
    ranked = sorted(seen.values(), key=lambda e: (-e['frames'], -sum(e['counts'])))
    if not ranked:
        raise RuntimeError('Gemma proposed no categories: pass --categories')
    obs = '\n'.join(f"- {e['name']}: {e['frames']} of {len(idx)} frames" +
                    (f" ({', '.join(map(str, e['counts']))})" if e['counts'] else '') for e in ranked)
    merge_prompt = (open(os.path.join(prompt_dir, 'gemma_categories_merge.txt')).read()
                    .replace('{num_frames}', str(len(idx))).replace('{observations}', obs).replace('{max_categories}', str(M)))
    cats, merge_text = None, None
    for attempt in range(cfg.max_attempts):
        merge_text, _ = _ask(cfg, urls[0], merge_prompt, None, seed=42 + attempt)
        res = _parse_json_array(merge_text or '')
        if isinstance(res, list):
            cats = [{'name': str(d['name']).strip(), 'definition': str(d.get('definition') or '').strip(),
                     'instance_rule': str(d.get('instance_rule') or '').strip()}
                    for d in res if isinstance(d, dict) and str(d.get('name') or '').strip()]
            names = [_norm_name(c['name']) for c in cats]
            cats = [c for k, c in enumerate(cats) if names.index(names[k]) == k][:M]   # no duplicates
            if cats:
                break
    if not cats:
        logger.warning('categories: merging the per-frame lists failed, taking the %d most frequent as named', M)
        cats = [{'name': e['name']} for e in ranked[:M]]
    logger.info('categories proposed by Gemma from %d frames in %.0f s: %s', len(idx), time.time() - t0,
                ', '.join(c['name'] for c in cats))
    logger.info('categories: for better results pass your own with --categories, each with a clear definition and '
                'instance rule (README, "Categories work better with a short definition")')
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json.dump({'frames': idx, 'per_frame': [{'frame': f, 'answer': t, 'categories': c} for f, t, c in per_frame],
                   'ranked': ranked, 'merge_answer': merge_text, 'categories': cats},
                  open(os.path.join(out_dir, 'categories_proposal.json'), 'w'), indent=1)
    return cats


def _iou(a, b):
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


# ============================================================================================================ SAM 3
def _select_candidate(state, box, rule):
    """Highest score x IoU(candidate box, prompt box) ('score_boxiou'), or highest score ('max_score')."""
    scores = state['scores']
    if rule == 'max_score' or len(scores) <= 1:
        return int(scores.argmax())
    H, W = state['original_height'], state['original_width']
    b = state['boxes'].float()
    b = torch.stack([b[:, 0] / W, b[:, 1] / H, b[:, 2] / W, b[:, 3] / H], dim=1)
    p = torch.as_tensor(box, dtype=b.dtype, device=b.device)
    ix1, iy1 = torch.maximum(b[:, 0], p[0]), torch.maximum(b[:, 1], p[1])
    ix2, iy2 = torch.minimum(b[:, 2], p[2]), torch.minimum(b[:, 3], p[3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    zero = torch.zeros((), dtype=b.dtype, device=b.device)
    area_p = max(p[2] - p[0], zero) * max(p[3] - p[1], zero)
    combined = scores.to(b.dtype).to(b.device) * inter / (area_b + area_p - inter).clamp(min=1e-9)
    return int(scores.argmax()) if float(combined.max()) <= 0 else int(combined.argmax())


def _clip_to_box(obj, margin):
    """Cut the mask to its prompt box enlarged by margin x box size; None if nothing is left."""
    xy = obj['sam3_masks']
    if xy.shape[0] == 0:
        return obj
    x0, y0, x1, y1 = [float(v) for v in obj['2dbox']]
    mw, mh = margin * (x1 - x0), margin * (y1 - y0)
    inside = (xy[:, 0] >= x0 - mw) & (xy[:, 0] <= x1 + mw) & (xy[:, 1] >= y0 - mh) & (xy[:, 1] <= y1 + mh)
    n_in = int(inside.sum())
    if n_in == 0:
        return None
    new = dict(obj)
    if n_in < xy.shape[0]:
        new['sam3_masks'] = xy[inside]
        new['area_ratio'] = float(new['area_ratio']) * n_in / xy.shape[0]
    new['box_clip'] = margin
    return new


def sam3_masks(frames, boxes, cfg, device):
    """One SAM 3 mask per Gemma box. frames: RGB uint8 arrays indexed by frame id. -> masks dict (module docstring)."""
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(device=device, checkpoint_path=None, load_from_HF=True, eval_mode=True)
    proc = Sam3Processor(model=model, device=device, confidence_threshold=float(cfg.confidence_threshold))
    no_amp = torch.autocast(device_type='cuda', enabled=False)
    out = {}
    for f in sorted(boxes['boxes_by_frame']):
        frame_boxes = boxes['boxes_by_frame'][f]
        if not frame_boxes:
            continue
        FH, FW = frames[f].shape[:2]
        states = {}   # the image is encoded once per frame (and once per zoom crop of the frame, see zoom_split)
        out[f] = []
        for box in frame_boxes:
            crop = tuple(box.get('zoom_crop') or (0, 0, FW, FH))
            X0, Y0, X1, Y1 = crop
            if crop not in states:
                with no_amp:
                    states[crop] = proc.set_image(Image.fromarray(np.ascontiguousarray(frames[f][Y0:Y1, X0:X1])))
            state = states[crop]
            xmin, ymin, xmax, ymax = box['2dbox']
            # the box in the encoded image's [0, 1] coordinates (= the frame's unless the box comes from a zoom crop)
            cb = [(xmin * FW - X0) / (X1 - X0), (ymin * FH - Y0) / (Y1 - Y0), (xmax * FW - X0) / (X1 - X0), (ymax * FH - Y0) / (Y1 - Y0)] \
                if 'zoom_crop' in box else box['2dbox']
            cxcywh = [float(np.clip(v, 0.0, 1.0)) for v in
                      ((cb[0] + cb[2]) / 2.0, (cb[1] + cb[3]) / 2.0, max(cb[2] - cb[0], 1e-4), max(cb[3] - cb[1], 1e-4))]
            text = (box.get('description') or '').strip() or box['label']
            with no_amp:   # one text + box grounding pass on the cached image features
                proc.reset_all_prompts(state)
                state['backbone_out'].update(proc.model.backbone.forward_text([text], device=device))
                state['geometric_prompt'] = proc.model._get_dummy_prompt()
                state = proc.add_geometric_prompt(box=cxcywh, label=True, state=state)
            obj = {'label': box['label'], '2dbox': box['2dbox'], 'obs_id_in_category': box['obs_id_in_category'],
                   'sam3_masks': torch.empty((0, 2), dtype=torch.float32), 'sam3_scores': 0.0, 'area_ratio': 0.0}
            if 'masks' in state and len(state['masks']) > 0:
                i = _select_candidate(state, cb, cfg.select_rule)
                mask = state['masks'][i, 0]
                H, W = mask.shape
                xy = torch.flip(mask.nonzero(), dims=[1]).float()
                if 'zoom_crop' in box:   # crop pixels -> the frame's [0, 1] coordinates
                    xy[:, 0] = (X0 + xy[:, 0] * (X1 - X0) / W) / FW
                    xy[:, 1] = (Y0 + xy[:, 1] * (Y1 - Y0) / H) / FH
                    W, H = FW, FH
                else:
                    xy[:, 0] /= W
                    xy[:, 1] /= H
                box_px = max((xmax - xmin) * W, 1e-6) * max((ymax - ymin) * H, 1e-6)
                obj.update(sam3_masks=xy.cpu(), sam3_scores=state['scores'][i].item(), area_ratio=float(xy.shape[0] / box_px))
            out[f].append(obj)
    del model, proc
    torch.cuda.empty_cache()
    if cfg.clip_to_box is not None:
        out = {f: [o for o in (_clip_to_box(o, float(cfg.clip_to_box)) for o in objs) if o is not None] for f, objs in out.items()}
    return out


# ============================================================================================================== driver
def load_boxes(path, n_frames):
    """A boxes.json written by an earlier run (proposals.replay) -> the boxes dict with integer frame ids. Gemma's answers
    vary from run to run even with fixed seeds, so a run that must reproduce a result (the examples) replays its boxes;
    the boxes of the zoom / split passes are included (their 'zoom_crop' tells SAM 3 the crop to segment on)."""
    b = json.load(open(path))
    b['boxes_by_frame'] = {int(f): v for f, v in b['boxes_by_frame'].items()}
    bad = [f for f in b['boxes_by_frame'] if not 0 <= f < n_frames]
    if bad:
        raise ValueError(f'proposals.replay: {path} has boxes on frames {bad[:5]}, the run has {n_frames} frames '
                         '(replay needs the same frames: same input, fps, start / end)')
    return b


def run(frame_paths, frames, categories, cfg, device, out_dir, gemma_done=None):
    """Stage 2. Writes out_dir/{boxes.json, gemma_answers.json, masks.bin} (+ boxes_first_pass.json, zoom_log.json with
    proposals.zoom.enabled; split_log.json when proposals.split split a frame); returns (boxes, masks).
    gemma_done: called once Gemma has answered, before SAM 3 (run.py --gemma_stop: one GPU)."""
    os.makedirs(out_dir, exist_ok=True)
    if cfg.get('replay'):   # Gemma's boxes of an earlier run: Gemma is not asked (no server, no API key), SAM 3 still runs
        boxes = load_boxes(cfg.replay, len(frames))
        logger.info('Gemma: boxes replayed from %s (Gemma not asked)', cfg.replay)
        json.dump(boxes, open(os.path.join(out_dir, 'boxes.json'), 'w'), indent=1)
    else:
        boxes, answers, slog = gemma_boxes(frame_paths, categories, cfg.gemma, frames, cfg.get('split'))
        if slog:
            json.dump(slog, open(os.path.join(out_dir, 'split_log.json'), 'w'), indent=1)
        if cfg.get('zoom') is not None and cfg.zoom.enabled:
            json.dump(boxes, open(os.path.join(out_dir, 'boxes_first_pass.json'), 'w'), indent=1)
            boxes, zlog = zoom_split(frames, boxes, categories, cfg.gemma, cfg.zoom)
            json.dump(zlog, open(os.path.join(out_dir, 'zoom_log.json'), 'w'), indent=1)
        json.dump(boxes, open(os.path.join(out_dir, 'boxes.json'), 'w'), indent=1)
        json.dump({str(k): v for k, v in answers.items()}, open(os.path.join(out_dir, 'gemma_answers.json'), 'w'), indent=1)
    n = sum(len(v) for v in boxes['boxes_by_frame'].values())
    logger.info('Gemma: %d boxes on %d frames (%s)', n, len(boxes['boxes_by_frame']),
                ', '.join(f'{k} {len(v)}' for k, v in boxes['boxes_by_category'].items()))
    if gemma_done:
        gemma_done()
    masks = sam3_masks(frames, boxes, cfg.sam3, device)
    torch.save(masks, os.path.join(out_dir, 'masks.bin'))
    return boxes, masks
