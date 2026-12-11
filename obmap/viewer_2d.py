"""viewer_2d.html: the 2D side of the association, one row ("tracklet") per multicut cluster, linked from viewer.html.

Per category:
  objects            the clusters with >= min_nV masks, named and coloured as in viewer.html ("{label}-{k}", k = index in
                     objects.bin)
  filtered clusters  the clusters with fewer masks (dropped before 3D); single-mask clusters are pooled into one row
  not clustered      the masks that never reached the multicut, by reason: no SAM 3 mask for the Gemma box, frame without
                     a reliable BA camera, mask < min_mask_pixels px, no IDFormer node
Each mask is a thumbnail: its frame cropped around it, the mask tinted in the row's colour and outlined; the strip above
the thumbnails marks the frames the row appears in. Needs <out>/association.json (written by the objects stage).
"""
import html
import json
import os

import cv2
import numpy as np

from .viewer import DISPLAY, golden, jpeg_b64

GRAY = [0.45, 0.45, 0.45]


def thumbnail(frame, xy, box, color, height=112, max_aspect=3.0, margin=0.15):
    """frame: RGB uint8; xy: (M, 2) mask pixels normalised (x, y) (may be empty: the box is shown); box [x0,y0,x1,y1] in
    [0,1]. -> base64 JPEG of the crop around the mask, the mask tinted with `color` and outlined."""
    H, W = frame.shape[:2]
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if len(xy):
        px = np.clip(np.rint(xy * [W, H]).astype(int), 0, [W - 1, H - 1])
        x0, y0 = px.min(0); x1, y1 = px.max(0) + 1
    else:
        x0, y0, x1, y1 = (int(round(v)) for v in (box[0] * W, box[1] * H, box[2] * W, box[3] * H))
        x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
    pad = int(margin * max(x1 - x0, y1 - y0)) + 4
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = frame[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    if len(xy):
        mask[px[:, 1] - y0, px[:, 0] - x0] = 1
    s = height / crop.shape[0]
    if crop.shape[1] * s > max_aspect * height:
        s = max_aspect * height / crop.shape[1]
    size = (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s)))
    out = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR).astype(np.float32)
    m = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    c = np.asarray(color, np.float32) * 255
    out[m > 0] = 0.55 * out[m > 0] + 0.45 * c
    out = out.astype(np.uint8)
    if len(xy):
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnt, -1, tuple(int(v) for v in c), 2)
    else:   # no mask: the Gemma box
        bx = [int(round((v - o) * s)) for v, o in zip((box[0] * W, box[1] * H, box[2] * W, box[3] * H), (x0, y0, x0, y0))]
        cv2.rectangle(out, (bx[0], bx[1]), (bx[2], bx[3]), tuple(int(v) for v in c), 2)
    return jpeg_b64(out, quality=82)


def page_data(out_dir, frames, rec, objects, masks, name):
    assoc = json.load(open(os.path.join(out_dir, 'association.json')))
    boxes = json.load(open(os.path.join(out_dir, 'proposals', 'boxes.json')))['boxes_by_frame']
    boxes = {int(f): v for f, v in boxes.items()}
    masks = {int(f): v for f, v in masks.items()}
    valid = {int(f): bool(ok) for f, ok in zip(rec['frame_indices'].tolist(), rec['frame_valid'].tolist())}
    min_nV, min_px = assoc['min_nV'], assoc['min_mask_pixels']
    obj_of = {(o['label'], tuple(sorted(o['obs_ids']))): k for k, o in enumerate(objects)}

    def obs_item(f, j, color):
        o = masks[f][j]
        xy = o['sam3_masks'].numpy() if hasattr(o['sam3_masks'], 'numpy') else np.asarray(o['sam3_masks'])
        desc = next((b.get('description', '') for b in boxes.get(f, [])
                     if b['label'] == o['label'] and b['obs_id_in_category'] == o['obs_id_in_category']), '')
        return {'f': f, 'img': thumbnail(frames[f], xy, o['2dbox'], color), 'desc': desc,
                'score': round(float(o.get('sam3_scores', 0.0)), 3), 'px': int(len(xy))}

    def group(kind, title, color, items, note=''):
        items = sorted(items, key=lambda it: it['f'])
        return {'kind': kind, 'title': title, 'color': color, 'note': note, 'items': items,
                'frames': sorted({it['f'] for it in items})}

    labels = sorted({b['label'] for v in boxes.values() for b in v} | {o['label'] for v in masks.values() for o in v})
    cats = []
    for label in labels:
        cat = assoc['categories'].get(label, {'obs': [], 'clusters': []})
        obs = [tuple(x) for x in cat['obs']]
        groups, singles, used = [], [], set()
        for ids in cat['clusters']:
            used.update(ids)
            k = obj_of.get((label, tuple(sorted(ids))))
            if k is not None:
                col = golden(k)
                groups.append(group('object', f"{DISPLAY.get(label, label)}-{k}", col, [obs_item(*obs[i], col) for i in ids],
                                    f'{len(ids)} masks, {len({obs[i][0] for i in ids})} frames'))
            elif len(ids) == 1:
                singles.append(obs_item(*obs[ids[0]], GRAY))
            else:
                groups.append(group('filtered', f'cluster of {len(ids)} masks', GRAY, [obs_item(*obs[i], GRAY) for i in ids],
                                    f'< min_nV = {min_nV} masks: no 3D object'))
        if singles:
            groups.append(group('filtered', f'{len(singles)} single-mask clusters', GRAY, singles,
                                f'< min_nV = {min_nV} masks: no 3D object'))
        # masks that never reached the multicut
        clustered = {obs[i] for i in used}
        in_scene = set(obs)
        no_node = [obs_item(*obs[i], GRAY) for i in range(len(obs)) if i not in used]
        invalid, small = [], []
        for f in sorted(masks):
            for j, o in enumerate(masks[f]):
                if o['label'] != label or (f, j) in in_scene or (f, j) in clustered:
                    continue
                (small if valid.get(f, True) else invalid).append(obs_item(f, j, GRAY))
        have_mask = {(f, o['obs_id_in_category']) for f in masks for o in masks[f] if o['label'] == label}
        no_sam = [{'f': f, 'img': thumbnail(frames[f], np.zeros((0, 2)), b['2dbox'], GRAY), 'desc': b.get('description', ''),
                   'score': 0.0, 'px': 0}
                  for f in sorted(boxes) for b in boxes[f] if b['label'] == label and (f, b['obs_id_in_category']) not in have_mask]
        for items, title, note in ((no_sam, 'no SAM 3 mask', 'Gemma box without a mask (box shown)'),
                                   (invalid, 'frame without a reliable camera', 'BA camera rests on too few observations'),
                                   (small, f'mask < {min_px} px', 'too small for IDFormer'),
                                   (no_node, 'no IDFormer node', 'empty mask on the token grid')):
            if items:
                groups.append(group('dropped', title, GRAY, items, note))
        n_obj = sum(g['kind'] == 'object' for g in groups)
        cats.append({'name': DISPLAY.get(label, label), 'groups': groups,
                     'summary': f"{n_obj} objects, {sum(len(g['items']) for g in groups)} masks"})
    return {'title': name, 'n_frames': len(frames), 'min_nV': min_nV, 'cats': cats}


def write_page_2d(out_dir, frames, rec, objects, masks, path, name):
    """viewer_2d.html for one run. -> number of thumbnails, or None when association.json is missing (an older run:
    rerun the objects stage)."""
    if not os.path.exists(os.path.join(out_dir, 'association.json')):
        return None
    d = page_data(out_dir, frames, rec, objects, masks, name)
    page = PAGE.replace('__TITLE__', html.escape(name)).replace('__DATA__', json.dumps(d).replace('</', '<\\/'))
    with open(path, 'w') as f:
        f.write(page)
    return sum(len(g['items']) for c in d['cats'] for g in c['groups'])


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>__TITLE__ 2D tracklets</title>
<style>
body{margin:0;background:#fff;color:#222;font:13px sans-serif}
#top{position:sticky;top:0;z-index:2;background:#fafafa;border-bottom:1px solid #ddd;padding:6px 12px;line-height:2}
#top label{margin-right:12px;white-space:nowrap} #top .g{display:inline-block;margin-right:20px}
main{padding:4px 12px 40px} h2{font-size:16px;margin:18px 0 4px} h3{font-size:13px;margin:12px 0 2px;color:#555;font-weight:normal}
.grp{border:1px solid #e3e3e3;border-radius:4px;margin:6px 0;padding:4px 6px}
.hd{display:flex;align-items:center;gap:8px} .hd b{white-space:nowrap} .hd .note{color:#777;font-size:12px;white-space:nowrap}
.sw{display:inline-block;width:12px;height:12px;border:1px solid #888;flex:none}
.tl{flex:1;height:8px;min-width:80px;background:#eee;position:relative} .tl i{position:absolute;top:0;bottom:0}
.th{display:flex;gap:4px;overflow-x:auto;padding:4px 0} .th figure{margin:0;flex:none;text-align:center}
.th img{height:var(--th,112px);display:block;border:1px solid #ccc} .th figcaption{font-size:10px;color:#666}
.dropped .hd b{color:#777} .hidden{display:none}
</style></head><body>
<div id="top"><span class="g"><b>__TITLE__</b>: 2D tracklets (one row per multicut cluster)</span>
 <span class="g"><a href="viewer.html">&#8592; 3D viewer</a></span>
 <span class="g">show: <label><input type="checkbox" class="k" value="object" checked> objects</label><label><input type="checkbox" class="k" value="filtered" checked> filtered clusters</label><label><input type="checkbox" class="k" value="dropped" checked> not clustered</label></span>
 <span class="g">category <select id="cat"><option value="">all</option></select></span>
 <span class="g">thumbnail size <input type="range" id="ths" min="48" max="224" value="112"></span></div>
<main id="main"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const css = c => `rgb(${c.map(v => Math.round(v * 255)).join(',')})`, esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const SECT = {object: 'objects (clusters with ≥ ' + D.min_nV + ' masks)', filtered: 'filtered clusters (< ' + D.min_nV + ' masks)', dropped: 'not clustered'};
let out = '';
D.cats.forEach((c, ci) => {
  document.getElementById('cat').insertAdjacentHTML('beforeend', `<option value="${ci}">${esc(c.name)}</option>`);
  out += `<section data-c="${ci}"><h2>${esc(c.name)} <span style="font-weight:normal;color:#777;font-size:13px">${esc(c.summary)}</span></h2>`;
  for (const kind of ['object', 'filtered', 'dropped']) {
    const gs = c.groups.filter(g => g.kind === kind); if (!gs.length) continue;
    out += `<div class="sect ${kind}" data-k="${kind}"><h3>${SECT[kind]}</h3>`;
    for (const g of gs) {
      const ticks = g.frames.map(f => `<i style="left:${100 * f / D.n_frames}%;width:${Math.max(100 / D.n_frames, 0.3)}%;background:${css(g.color)}"></i>`).join('');
      out += `<div class="grp"><div class="hd"><span class="sw" style="background:${css(g.color)}"></span><b>${esc(g.title)}</b>` +
        `<span class="note">${esc(g.note)}</span><span class="tl" title="frames it appears in (of ${D.n_frames})">${ticks}</span></div><div class="th">` +
        g.items.map(it => `<figure><img loading="lazy" src="data:image/jpeg;base64,${it.img}" title="frame ${it.f}${it.desc ? ': ' + esc(it.desc) : ''}\nSAM 3 score ${it.score}, ${it.px} px">` +
          `<figcaption>frame ${it.f}</figcaption></figure>`).join('') + '</div></div>';
    }
    out += '</div>';
  }
  out += '</section>';
});
document.getElementById('main').innerHTML = out || '<p>no detections</p>';
function filter() {
  const ks = new Set([...document.querySelectorAll('.k:checked')].map(e => e.value)), c = document.getElementById('cat').value;
  document.querySelectorAll('section').forEach(s => s.classList.toggle('hidden', c !== '' && s.dataset.c !== c));
  document.querySelectorAll('.sect').forEach(s => s.classList.toggle('hidden', !ks.has(s.dataset.k)));
}
document.querySelectorAll('.k').forEach(e => e.onchange = filter); document.getElementById('cat').onchange = filter;
document.getElementById('ths').oninput = e => document.body.style.setProperty('--th', e.target.value + 'px');
</script></body></html>"""
