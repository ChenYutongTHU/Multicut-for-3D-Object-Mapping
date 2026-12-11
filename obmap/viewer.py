"""Stage 5: one self-contained Three.js page per video (no server needed; open it in a browser).

White background; top bar:
boxes / points toggles, box colour per instance or per category, point colour per instance / per category / RGB, point size
and box line width sliders, "Save PNG" (1x / 2x / 4x, transparent background). Right column: one checkbox per object
"{label}-{k}" (k = its index in objects.bin) + all / none / per category, and per-object labels.
Points: each object's masks lifted on the reconstruction (conf > 1.05, BA-valid frames), only those inside its own box,
<= max_pts per object; RGB = the frame colour. Context points (top toggle, off at start): the confident scene points
around the boxes; a slider keeps the top x % by confidence. z is up (gravity-aligned reconstruction); the first view looks
from behind the cameras, framed on the boxes.
"""
import base64
import colorsys
import html
import json
import logging
import os
import shutil
import subprocess

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


DISPLAY = {'violin or viola or cello or double bass': 'violin family', 'guitar or ukulele': 'guitar',
           'sofa or chair or bench': 'seat', 'floating pier or dock': 'pier'}


PALETTE = ['#c0001a', '#1a7a1a', '#1f3fbf', '#b34d00', '#6a1b9a', '#a0157a', '#7a4a12', '#006666', '#800000', '#000075',
           '#5c5c00', '#0b5394', '#8b1a4a', '#3d2b8f', '#2e5e3a', '#9c2a00', '#4a5d23', '#5b0f6b', '#00587a', '#6b3a00']


def luminance(c):
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def golden(i):
    """Color i: PALETTE first, then golden-angle hues skipping yellow (0.11-0.2) and cyan (0.42-0.56), dark enough for white."""
    if i < len(PALETTE):
        h = PALETTE[i].lstrip('#'); return [round(int(h[j:j + 2], 16) / 255, 4) for j in (0, 2, 4)]
    h = (0.03 + i * 0.61803398875) % 1.0
    while 0.11 <= h <= 0.2 or 0.42 <= h <= 0.56:
        h = (h + 0.61803398875) % 1.0
    v = (0.5, 0.6, 0.7)[i % 3]
    while luminance(colorsys.hsv_to_rgb(h, 0.9, v)) > 0.18:     # greens are bright at any v: darken until dark enough
        v -= 0.03
    return [round(c, 4) for c in colorsys.hsv_to_rgb(h, 0.9, v)]


assert max(luminance(golden(i)) for i in range(200)) <= 0.2, 'a color is too light for white'


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def corners(b):
    c, A, e = (np.asarray(b[k], np.float64) for k in ('centroid', 'axes', 'extents'))
    s = np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)]) * 2 - 1
    return c + (s * e / 2) @ A


def in_box(p, b):
    loc = (p - np.asarray(b['centroid'], np.float64)) @ np.asarray(b['axes'], np.float64).T
    return np.all(np.abs(loc) <= 0.5 * np.asarray(b['extents'], np.float64), axis=1)


def scene_data(rec, objs, name, hide=(), max_pts=30000, seed=0, ctx_max=600_000, ctx_margin=0.3, ctx_start=0.05):
    """rec: the reconstruction; objs: objects with 'mask_xyi' and 'bbox3d'. -> the page's data dict."""
    P, C, I = rec['points'].float(), rec['points_conf'].float(), rec['images']
    if I.shape[1] == 3:
        I = I.permute(0, 2, 3, 1)
    I = I.float(); I = I / 255. if I.max() > 1.5 else I
    valid = torch.as_tensor(rec.get('frame_valid', torch.ones(len(P), dtype=torch.bool))).bool()
    rng = np.random.default_rng(seed)
    cats = sorted({DISPLAY.get(o['label'], o['label']) for o in objs})
    xyz, rgb, iid, insts = [], [], [], []
    for k, o in enumerate(objs):
        b = o.get('bbox3d')
        if b is None:
            continue
        m = torch.as_tensor(o['mask_xyi']).long()
        x, y, i = m[:, 0], m[:, 1], m[:, 2]
        ok = (C[i, y, x] > 1.05) & valid[i]
        p = P[i, y, x][ok].double().numpy(); c = I[i, y, x][ok].numpy()
        inside = in_box(p, b) if len(p) else np.zeros(0, bool)
        p, c = p[inside], c[inside]
        if len(p) > max_pts:
            j = rng.choice(len(p), max_pts, replace=False); p, c = p[j], c[j]
        xyz.append(p.astype(np.float32)); rgb.append((np.clip(c, 0, 1) * 255).astype(np.uint8)); iid.append(np.full(len(p), len(insts), np.uint16))
        lab = DISPLAY.get(o['label'], o['label'])
        insts.append({'k': k, 'label': lab, 'cat': cats.index(lab), 'color': golden(k),
                      'corners': np.round(corners(b), 4).tolist(), 'n': int(len(p)), 'show': k not in hide,
                      'ext': float(np.max(b['extents']))})
    xyz, rgb, iid = np.concatenate(xyz), np.concatenate(rgb), np.concatenate(iid)
    # context points: every confident point (conf > 1.05, valid photos) inside the large axis-aligned box around the boxes
    # ticked at start (+ ctx_margin of its size), random <= ctx_max, sorted by confidence (best first): the page's
    # "keep top x %" slider just draws the first x % of them
    shown = [t for t in insts if t['show']] or insts
    cc = np.concatenate([np.asarray(t['corners']) for t in shown]); lo0, hi0 = cc.min(0), cc.max(0); size = np.maximum(hi0 - lo0, 1e-6)
    lo, hi = lo0 - ctx_margin * size, hi0 + ctx_margin * size
    ok = (C > 1.05) & valid[:, None, None]
    pp = P[ok].double().numpy(); cf = C[ok].numpy(); cr = I[ok].numpy()
    m = np.all((pp >= lo) & (pp <= hi), axis=1); pp, cf, cr = pp[m], cf[m], cr[m]
    # outside distance: largest per-axis distance beyond the hull, in units of the hull size (0 inside)
    dq = (np.maximum(np.maximum(lo0 - pp, pp - hi0), 0) / size).max(1)
    if len(pp) > ctx_max:   # near points first (<= the start margin), the rest filled at random
        near = np.flatnonzero(dq <= ctx_start); far = np.flatnonzero(dq > ctx_start)
        if len(near) >= ctx_max:
            j = rng.choice(near, ctx_max, replace=False)
        else:
            j = np.concatenate([near, rng.choice(far, ctx_max - len(near), replace=False)])
        pp, cf, cr, dq = pp[j], cf[j], cr[j], dq[j]
    o = np.argsort(-cf); pp, cr = pp[o].astype(np.float32), (np.clip(cr[o], 0, 1) * 255).astype(np.uint8)
    dq = np.clip(np.round(dq[o] / ctx_margin * 255), 0, 255).astype(np.uint8)   # 0..255 = 0..ctx_margin
    # first view: centre = median of the shown boxes' centres, from behind the photographers (mean viewing direction)
    cen = np.array([np.mean(t['corners'], 0) for t in insts if t['show']] or [np.mean(t['corners'], 0) for t in insts])
    ctr = np.median(cen, 0)
    span = np.percentile(np.linalg.norm(cen - ctr, axis=1), 90) + np.median([t['ext'] for t in insts])
    c2w = rec['cameras']['c2w'].double().numpy()
    fwd = c2w[valid.numpy(), :3, 2].mean(0); fwd[2] = 0; fwd /= max(np.linalg.norm(fwd), 1e-9)
    eye = ctr - fwd * 1.6 * span + np.array([0, 0, 1.0 * span])
    return {'scene': name, 'geometry': 'pi3x', 'cats': cats, 'cat_colors': [golden(len(PALETTE) - 1 - j) for j in range(len(cats))],
            'insts': insts, 'xyz': b64(xyz), 'rgb': b64(rgb), 'iid': b64(iid), 'n': int(len(xyz)),
            'ctx_xyz': b64(pp), 'ctx_rgb': b64(cr), 'ctx_n': int(len(pp)), 'ctx_box': [lo.round(3).tolist(), hi.round(3).tolist()],
            'ctx_d': b64(dq), 'ctx_margin': ctx_margin, 'ctx_start': ctx_start,
            'target': ctr.round(4).tolist(), 'eye': eye.round(4).tolist(), 'span': float(span)}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
html,body{margin:0;height:100%;background:#fff;color:#222;font:13px sans-serif;overflow:hidden}
#top{position:absolute;left:0;right:260px;top:0;padding:6px 10px;background:#fafafa;border-bottom:1px solid #ddd;line-height:2}
#top label{margin-right:12px;white-space:nowrap} #top .g{display:inline-block;margin-right:18px}
#side{position:absolute;right:0;top:0;bottom:0;width:260px;overflow-y:auto;background:#fafafa;border-left:1px solid #ddd;padding:6px 8px;box-sizing:border-box}
#side label{display:block;white-space:nowrap} #side .row{display:flex;align-items:center} #side .row label{flex:1;overflow:hidden} #side .lab{margin-left:4px} #side .sw{display:inline-block;width:10px;height:10px;margin:0 4px;vertical-align:middle;border:1px solid #888}
#view{position:absolute;left:0;right:260px;bottom:0} button{font-size:12px}
#strip{position:absolute;left:0;right:260px;background:#f4f4f4;border-bottom:1px solid #ddd;padding:4px 10px;box-sizing:border-box;--sh:32vh}
#panes{display:flex;gap:10px;height:var(--sh)} .pane{height:100%;display:flex;flex-direction:column;min-width:0}
.pane .cap{font-size:11px;color:#555;height:16px;white-space:nowrap;overflow:hidden}
.pane video,.pane canvas{height:calc(100% - 16px);width:auto;max-width:100%;object-fit:contain;background:#000;display:block}
#legend{flex:1;min-width:130px;height:100%;overflow-y:auto;font-size:12px;border-left:1px solid #ddd;padding-left:8px}
#legend .it{white-space:nowrap;line-height:1.6} #legend .sw{display:inline-block;width:10px;height:10px;margin-right:5px;vertical-align:middle;border:1px solid #888}
#sctl{padding-top:4px;white-space:nowrap} #fr{width:40%;vertical-align:middle} #sctl input{vertical-align:middle}
</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script></head><body>
<div id="top">
 <span class="g"><b>__TITLE__</b></span>
 <span class="g" id="g2d" style="display:none"><label><input type="checkbox" id="show2d" checked> 2D panels</label><a id="link2d" href="viewer_2d.html" target="_blank" style="display:none">2D tracklets &#8599;</a></span>
 <span class="g"><label><input type="checkbox" id="showBox" checked> boxes</label><label><input type="checkbox" id="showPts" checked> points</label><label><input type="checkbox" id="showCtx"> context points</label></span>
 <span class="g">context extent <input type="range" id="cx" min="0" max="255" step="1" value="0"> <span id="cxv"></span>,
  keep top <input type="range" id="cq" min="1" max="100" step="1" value="50"> <span id="cqv">50</span> % by confidence,
  <label><input type="radio" name="cc" value="rgb" checked> RGB</label><label><input type="radio" name="cc" value="gray"> gray</label></span>
 <span class="g">box color: <label><input type="radio" name="bc" value="inst" checked> per instance</label><label><input type="radio" name="bc" value="sem"> per semantic</label></span>
 <span class="g">point color: <label><input type="radio" name="pc" value="inst"> per instance</label><label><input type="radio" name="pc" value="sem"> per semantic</label><label><input type="radio" name="pc" value="rgb" checked> RGB</label></span>
 <span class="g">point size <input type="range" id="psz" min="0.5" max="12" step="0.5" value="3"> <span id="pszv">3</span> px</span>
 <span class="g">context size <input type="range" id="csz" min="0.1" max="12" step="0.1" value="2"> <span id="cszv">2</span> px</span>
 <span class="g">label size <input type="range" id="lsz" min="0.5" max="4" step="0.1" value="1"> <span id="lszv">1</span></span>
 <span class="g">box line <input type="range" id="lw" min="0.5" max="10" step="0.5" value="2.5"> <span id="lwv">2.5</span> px</span>
 <span class="g">save PNG <button data-s="1">1x</button> <button data-s="2">2x</button> <button data-s="4">4x</button> <label title="PNG background: transparent (on) or white (off)"><input type="checkbox" id="transp" checked> transparent</label> <button id="resetv">reset view</button></span>
</div>
<div id="side"><div><b>instances</b> <button id="all">all</button> <button id="none">none</button></div>
<div style="margin:2px 0">labels: <button id="lall">all</button> <button id="lnone">none</button> <button id="lcat" title="one label per category, on its ticked instance with the most points">one per category</button></div>
<div id="catbtn"></div><div class="row" style="color:#666;font-size:11px"><span style="flex:1">show</span><span>label</span></div><div id="list"></div></div>
<div id="strip" style="display:none"><div id="panes">
 <div class="pane" id="inpane"><div class="cap" id="inpcap">input video</div></div>
 <div class="pane"><div class="cap">2D detections (Gemma 4) <span id="detn"></span></div><canvas id="det"></canvas></div>
 <div id="legend"></div></div>
 <div id="sctl"><button id="play">&#9654; play</button> frame <input type="range" id="fr" min="0" value="0"> <span id="frv"></span>
  <span style="margin-left:18px">panel size <input type="range" id="sh" min="12" max="60" value="32"></span></div>
</div>
<div id="view"></div>
<script id="data" type="application/json">__DATA__</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {LineSegments2} from 'three/addons/lines/LineSegments2.js';
import {LineSegmentsGeometry} from 'three/addons/lines/LineSegmentsGeometry.js';
import {LineMaterial} from 'three/addons/lines/LineMaterial.js';
const D = JSON.parse(document.getElementById('data').textContent);
const dec = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
const XYZ = dec(D.xyz, Float32Array), RGB = dec(D.rgb, Uint8Array), IID = dec(D.iid, Uint16Array);
const CXYZ = dec(D.ctx_xyz, Float32Array), CRGB = dec(D.ctx_rgb, Uint8Array), CD = dec(D.ctx_d, Uint8Array);
const view = document.getElementById('view'), top = document.getElementById('top');
const renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true, alpha: true});
renderer.setClearColor(0xffffff, 1); view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, D.span * 0.002, D.span * 200);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
function resetView() { camera.position.set(...D.eye); controls.target.set(...D.target); controls.update(); }
resetView();
// points: one cloud, per-point color buffer rewritten on mode change, per-instance visibility by alpha-less discard via draw groups
const N = D.n, ins = D.insts;
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(XYZ, 3));
const col = new Float32Array(N * 3); geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
const start = [], count = []; { let s = 0; for (let j = 0; j < ins.length; j++) { start.push(s); count.push(ins[j].n); s += ins[j].n; } }
const pmat = new THREE.PointsMaterial({size: 3, sizeAttenuation: false, vertexColors: true});
const clouds = ins.map((t, j) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', geo.attributes.position); g.setAttribute('color', geo.attributes.color);
  g.setDrawRange(start[j], count[j]); const p = new THREE.Points(g, pmat); scene.add(p); return p; });
// context points (sorted by confidence, best first): draw range = top x %
// + extent: only points at most x (x the size of the box hull) outside the hull of the boxes ticked at start; both filters
// rewrite the buffers on the CPU (selected points first, in confidence order)
const cgeo = new THREE.BufferGeometry(), cpos = new Float32Array(D.ctx_n * 3); cgeo.setAttribute('position', new THREE.BufferAttribute(cpos, 3));
const ccol = new Float32Array(D.ctx_n * 3); cgeo.setAttribute('color', new THREE.BufferAttribute(ccol, 3));
const cmat = new THREE.PointsMaterial({size: 2, sizeAttenuation: false, vertexColors: true});
const ctx = new THREE.Points(cgeo, cmat); ctx.renderOrder = -1; scene.add(ctx);
// context point size in device px (= slider x pixel ratio x PNG scale); GPUs draw points >= 1 device px, so below 1 px the point
// stays 1 px and fades instead (opacity = size): 0.1 -> a 1 px dot at 10 % opacity
function setCtxSize(px) { const lo = px < 1; cmat.size = lo ? 1 : px; cmat.transparent = lo; cmat.opacity = lo ? px : 1;
  cmat.depthWrite = !lo; cmat.needsUpdate = true; }
const cq = document.getElementById('cq'), cx = document.getElementById('cx');
cx.value = Math.round(D.ctx_start / D.ctx_margin * 255); cq.value = D.ctx_keep;
function ctxUpdate() {
  const g = document.querySelector('input[name=cc]:checked').value === 'gray', thr = +cx.value;
  let m = 0; for (let i = 0; i < D.ctx_n; i++) if (CD[i] <= thr) m++;
  const keep = Math.round(m * cq.value / 100); let k = 0;
  for (let i = 0; i < D.ctx_n && k < keep; i++) { if (CD[i] > thr) continue;
    for (let c = 0; c < 3; c++) { cpos[3*k+c] = CXYZ[3*i+c]; ccol[3*k+c] = g ? 0.72 : CRGB[3*i+c] / 255; } k++; }
  cgeo.attributes.position.needsUpdate = true; cgeo.attributes.color.needsUpdate = true; cgeo.setDrawRange(0, k);
  cgeo.computeBoundingSphere();
  document.getElementById('cqv').textContent = cq.value;
  document.getElementById('cxv').textContent = `+${Math.round(thr / 255 * D.ctx_margin * 100)} % (${k} pts)`;
}
function ctxColor() { ctxUpdate(); } function ctxRange() { ctxUpdate(); }
cq.oninput = ctxUpdate; cx.oninput = ctxUpdate; document.querySelectorAll('input[name=cc]').forEach(e => e.onchange = ctxUpdate);
const boxes = ins.map(t => { const c = t.corners, pos = [];
  for (let a = 0; a < 8; a++) for (let b = a + 1; b < 8; b++) if ([1, 2, 4].includes(a ^ b)) pos.push(...c[a], ...c[b]);
  const g = new LineSegmentsGeometry(); g.setPositions(pos);
  const m = new LineMaterial({color: 0x000000, linewidth: 2.5, worldUnits: false});
  const l = new LineSegments2(g, m); scene.add(l); return l; });
const lsz = document.getElementById('lsz');
function makeLabel(text, rgb) {
  const fs = 48, cv = document.createElement('canvas'), c0 = cv.getContext('2d');
  c0.font = `bold ${fs}px sans-serif`; const w = Math.ceil(c0.measureText(text).width) + 16;
  cv.width = w; cv.height = fs + 16; const c = cv.getContext('2d');
  c.font = `bold ${fs}px sans-serif`; c.textAlign = 'center'; c.textBaseline = 'middle';
  c.lineWidth = 8; c.strokeStyle = '#fff'; c.lineJoin = 'round'; c.strokeText(text, w / 2, cv.height / 2);
  c.fillStyle = `rgb(${rgb.map(v => Math.round(v * 255)).join(',')})`; c.fillText(text, w / 2, cv.height / 2);
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({map: tex, sizeAttenuation: false, depthTest: false, transparent: true}));
  sp.userData.aspect = w / cv.height; sp.center.set(0.5, 0); sp.renderOrder = 10; return sp;
}
const labels = ins.map(() => null);
function labelScale() { labels.forEach(l => { if (l) { const h = 0.03 * +lsz.value; l.scale.set(h * l.userData.aspect, h, 1); } });
  document.getElementById('lszv').textContent = lsz.value; }
function buildLabels(bc) {
  ins.forEach((t, j) => { if (labels[j]) { scene.remove(labels[j]); labels[j].material.map.dispose(); labels[j].material.dispose(); }
    const c = t.corners, top = Math.max(...c.map(p => p[2]));
    const l = makeLabel(t.label, bc === 'inst' ? t.color : D.cat_colors[t.cat]);
    l.position.set(c.reduce((s, p) => s + p[0], 0) / 8, c.reduce((s, p) => s + p[1], 0) / 8, top); scene.add(l); labels[j] = l; });
  labelScale();
}
lsz.oninput = labelScale;
function colorize() {
  const pc = document.querySelector('input[name=pc]:checked').value, bc = document.querySelector('input[name=bc]:checked').value;
  for (let i = 0; i < N; i++) { const t = ins[IID[i]];
    const c = pc === 'rgb' ? [RGB[3*i] / 255, RGB[3*i+1] / 255, RGB[3*i+2] / 255] : pc === 'inst' ? t.color : D.cat_colors[t.cat];
    col[3*i] = c[0]; col[3*i+1] = c[1]; col[3*i+2] = c[2]; }
  geo.attributes.color.needsUpdate = true;
  ins.forEach((t, j) => boxes[j].material.color.setRGB(...(bc === 'inst' ? t.color : D.cat_colors[t.cat])));
  buildLabels(bc); visibility();
}
function visibility() {
  const sb = document.getElementById('showBox').checked, sp = document.getElementById('showPts').checked;
  ins.forEach((t, j) => { const on = document.getElementById('i' + j).checked; boxes[j].visible = sb && on; clouds[j].visible = sp && on; });
  ctx.visible = document.getElementById('showCtx').checked;
  // a label is drawn when its instance is shown AND its own "label" box is ticked
  ins.forEach((t, j) => { if (labels[j]) labels[j].visible = document.getElementById('i' + j).checked && document.getElementById('l' + j).checked; });
}
// side list
const hex = c => '#' + c.map(v => Math.round(v * 255).toString(16).padStart(2, '0')).join('');
document.getElementById('list').innerHTML = ins.map((t, j) =>
  `<div class="row"><label title="${t.n} points, longest side ${t.ext.toFixed(1)} m"><input type="checkbox" id="i${j}" ${t.show ? 'checked' : ''}>` +
  `<span class="sw" style="background:${hex(t.color)}"></span>${t.label}-${t.k}</label>` +
  `<input type="checkbox" class="lab" id="l${j}" title="draw the label of ${t.label}-${t.k}"></div>`).join('');
const setLab = f => { ins.forEach((t, j) => document.getElementById('l' + j).checked = f(j)); visibility(); };
document.getElementById('lall').onclick = () => setLab(() => true);
document.getElementById('lnone').onclick = () => setLab(() => false);
document.getElementById('lcat').onclick = () => { const best = {};
  ins.forEach((t, j) => { if (document.getElementById('i' + j).checked && (best[t.cat] === undefined || t.n > ins[best[t.cat]].n)) best[t.cat] = j; });
  const b = new Set(Object.values(best)); setLab(j => b.has(j)); };
document.getElementById('catbtn').innerHTML = D.cats.map((c, j) =>
  `<label><input type="checkbox" class="cat" data-c="${j}" checked><span class="sw" style="background:${hex(D.cat_colors[j])}"></span><i>${c}</i></label>`).join('');
document.querySelectorAll('.cat').forEach(e => e.onchange = () => { ins.forEach((t, j) => { if (t.cat == e.dataset.c) document.getElementById('i' + j).checked = e.checked; }); visibility(); });
document.getElementById('all').onclick = () => { ins.forEach((t, j) => document.getElementById('i' + j).checked = true); visibility(); };
document.getElementById('none').onclick = () => { ins.forEach((t, j) => document.getElementById('i' + j).checked = false); visibility(); };
document.querySelectorAll('#list input,#showBox,#showPts,#showCtx').forEach(e => e.onchange = visibility);
document.querySelectorAll('input[name=pc],input[name=bc]').forEach(e => e.onchange = colorize);
const psz = document.getElementById('psz'), lw = document.getElementById('lw');
psz.oninput = () => { pmat.size = +psz.value; document.getElementById('pszv').textContent = psz.value; };
const csz = document.getElementById('csz');
csz.oninput = () => { setCtxSize(+csz.value); document.getElementById('cszv').textContent = csz.value; };
lw.oninput = () => { boxes.forEach(b => b.material.linewidth = +lw.value); document.getElementById('lwv').textContent = lw.value; };
document.getElementById('resetv').onclick = resetView;
// 2D strip (D.strip): the input clip | the sampled frame with Gemma's boxes | category legend, one frame slider for both
const S = D.strip, strip = document.getElementById('strip');
if (S) {
  document.getElementById('g2d').style.display = ''; strip.style.display = '';
  if (D.link2d) document.getElementById('link2d').style.display = '';
  document.getElementById('show2d').onchange = e => { strip.style.display = e.target.checked ? '' : 'none'; resize(); };
  const sh = document.getElementById('sh'); sh.oninput = () => { strip.style.setProperty('--sh', sh.value + 'vh'); resize(); };
  const nF = S.frames.length, css = c => `rgb(${c.map(v => Math.round(v * 255)).join(',')})`;
  const imgs = S.frames.map(b => { const im = new Image(); im.src = 'data:image/jpeg;base64,' + b; return im; });
  const det = document.getElementById('det'), dc = det.getContext('2d'); det.width = S.w; det.height = S.h;
  const playBtn = document.getElementById('play'), fr = document.getElementById('fr'), frv = document.getElementById('frv');
  let vid = null, inp = null, cur = -1, timer = null;
  if (S.video) {
    vid = document.createElement('video'); vid.src = 'data:video/mp4;base64,' + S.video;
    vid.controls = true; vid.muted = true; vid.playsInline = true; document.getElementById('inpane').appendChild(vid);
    vid.addEventListener('loadedmetadata', resize);
  } else {
    inp = document.createElement('canvas'); inp.width = S.w; inp.height = S.h; document.getElementById('inpane').appendChild(inp);
    document.getElementById('inpcap').textContent = 'input frames';
  }
  document.getElementById('legend').innerHTML = '<div style="color:#666;font-size:11px">category: this frame / all frames</div>' +
    S.cats.map((c, j) => `<div class="it" title="${c}"><span class="sw" style="background:${css(S.colors[j])}"></span>${c} ` +
      `<span style="color:#666"><span id="lc${j}">0</span> / ${S.counts[j]}</span></div>`).join('');
  function draw(k) {
    const im = imgs[k];
    if (!im.complete) { im.onload = () => { if (cur === k) draw(k); }; return; }
    dc.drawImage(im, 0, 0, S.w, S.h);
    if (inp) inp.getContext('2d').drawImage(im, 0, 0, S.w, S.h);
    const lw = Math.max(2, S.h / 200), fs = Math.max(11, Math.round(S.h / 30));
    dc.font = `bold ${fs}px sans-serif`; dc.textBaseline = 'top';
    for (const [c, x0, y0, x1, y1] of S.dets[k]) {
      const X0 = x0 * S.w, Y0 = y0 * S.h, col = css(S.colors[c]);
      dc.strokeStyle = col; dc.lineWidth = lw; dc.strokeRect(X0, Y0, (x1 - x0) * S.w, (y1 - y0) * S.h);
      const tw = dc.measureText(S.cats[c]).width + 6, ty = Y0 >= fs + 4 ? Y0 - fs - 4 : Y0;
      dc.fillStyle = col; dc.fillRect(X0 - lw / 2, ty, tw, fs + 4); dc.fillStyle = '#fff'; dc.fillText(S.cats[c], X0 + 3 - lw / 2, ty + 2);
    }
  }
  function setFrame(k) {
    if (k === cur) return; cur = k; draw(k); fr.value = k;
    frv.textContent = `${k + 1} / ${nF}` + (S.t ? `  (${S.t[k].toFixed(2)} s)` : '');
    document.getElementById('detn').textContent = `: ${S.dets[k].length} boxes`;
    const cnt = S.cats.map(() => 0); S.dets[k].forEach(d => cnt[d[0]]++);
    S.cats.forEach((c, j) => document.getElementById('lc' + j).textContent = cnt[j]);
  }
  fr.max = nF - 1;
  const nearest = t => { let b = 0; for (let i = 1; i < nF; i++) if (Math.abs(S.t[i] - t) < Math.abs(S.t[b] - t)) b = i; return b; };
  if (vid) {   // the boxes follow the video: the sampled frame nearest to its current time
    const follow = () => setFrame(nearest(vid.currentTime));
    const loop = () => { follow(); if (!vid.paused) requestAnimationFrame(loop); };
    vid.addEventListener('seeked', follow); vid.addEventListener('timeupdate', follow);
    vid.addEventListener('play', () => { playBtn.innerHTML = '&#10074;&#10074; pause'; requestAnimationFrame(loop); });
    vid.addEventListener('pause', () => playBtn.innerHTML = '&#9654; play');
  }
  fr.oninput = () => { const k = +fr.value; if (vid) { vid.pause(); vid.currentTime = S.t[k]; } setFrame(k); };
  playBtn.onclick = () => {
    if (vid) { vid.paused ? vid.play() : vid.pause(); return; }
    if (timer) { clearInterval(timer); timer = null; playBtn.innerHTML = '&#9654; play'; }
    else { timer = setInterval(() => setFrame((cur + 1) % nF), 1000 / S.fps); playBtn.innerHTML = '&#10074;&#10074; pause'; }
  };
  det.onmousemove = e => {   // tooltip: the smallest box under the mouse, with Gemma's description
    const r = det.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
    let best = null, ba = 2;
    for (const d of S.dets[cur]) if (x >= d[1] && x <= d[3] && y >= d[2] && y <= d[4] && (d[3] - d[1]) * (d[4] - d[2]) < ba) { ba = (d[3] - d[1]) * (d[4] - d[2]); best = d; }
    det.title = best ? `${S.cats[best[0]]}: ${best[5]}` : '';
  };
  setFrame(0);
}
function resize() {
  const th = top.offsetHeight, sv = S && strip.style.display !== 'none' ? strip.offsetHeight : 0;
  strip.style.top = th + 'px';
  const w = view.parentElement.clientWidth - 260, h = window.innerHeight - th - sv;
  view.style.top = (th + sv) + 'px'; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
  boxes.forEach(b => b.material.resolution.set(w * renderer.getPixelRatio(), h * renderer.getPixelRatio()));
}
window.addEventListener('resize', resize);
// snapshot at s x: point size and line width scaled with the resolution so the PNG looks like the screen
document.querySelectorAll('button[data-s]').forEach(btn => btn.onclick = () => {
  const s = +btn.dataset.s, pr = renderer.getPixelRatio(), ps = pmat.size, w = view.clientWidth, h = view.clientHeight;
  const cs = +csz.value; renderer.setPixelRatio(s); renderer.setSize(w, h, false); pmat.size = ps * s; setCtxSize(cs * s);
  boxes.forEach(b => { b.material.resolution.set(w * s, h * s); b.material.linewidth = +lw.value * s; });
  const tr = document.getElementById('transp').checked; renderer.setClearColor(0xffffff, tr ? 0 : 1);
  renderer.render(scene, camera);
  const a = document.createElement('a'); a.download = `${D.scene}_${D.geometry}_${s}x.png`; a.href = renderer.domElement.toDataURL('image/png'); a.click();
  renderer.setClearColor(0xffffff, 1); renderer.setPixelRatio(pr); pmat.size = ps; setCtxSize(cs); boxes.forEach(b => b.material.linewidth = +lw.value); resize();
});
colorize(); ctxUpdate(); visibility(); resize();
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
</script></body></html>"""


def jpeg_b64(rgb, quality=80):
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode()


def resize_to_height(img, h):
    H, W = img.shape[:2]
    return img if H <= h else cv2.resize(img, (max(2, round(W * h / H / 2) * 2), h), interpolation=cv2.INTER_AREA)


def ffmpeg_exe():
    try:
        import imageio_ffmpeg   # the ptv3 env's bundled static ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which('ffmpeg')


def clip_video(src, t0, t1, path, height=480):
    """src between t0 and t1 (s) as an H.264 mp4 (browser-playable) at most `height` px high, no audio. -> success."""
    ff = ffmpeg_exe()
    if not ff:
        return False
    cmd = [ff, '-hide_banner', '-loglevel', 'error', '-y', '-ss', f'{t0:.3f}', '-i', src, '-t', f'{t1 - t0:.3f}',
           '-vf', f'scale=-2:min({height}\\,ih)', '-an', '-c:v', 'libx264', '-crf', '28', '-preset', 'veryfast',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path]
    return subprocess.run(cmd).returncode == 0 and os.path.exists(path)


def strip_data(out_dir, frames, cats, cat_colors, height=480, max_video_mb=64):
    """The 2D strip of the page: the input clip (480p mp4, None for a photo folder or without ffmpeg), the sampled frames
    (480p JPEG), their times in the clip, and Gemma's boxes per frame coloured per category (the 3D page's category
    colours where the category has objects)."""
    meta = json.load(open(os.path.join(out_dir, 'frames', 'frames.json')))
    names = [meta['frames'][f'{i:06d}'] for i in range(len(frames))]
    src, t, video = meta.get('source'), None, None
    if src and os.path.isfile(src) and all('@' in n for n in names):   # a video (photo folders have no times)
        ts = [float(n.rsplit('@', 1)[1].rstrip('s')) for n in names]
        t = [round(x - ts[0], 3) for x in ts]
        tmp = os.path.join(out_dir, '.viewer_clip.mp4')
        if clip_video(src, ts[0], ts[-1] + 0.5, tmp, height):
            mb = os.path.getsize(tmp) / 2 ** 20
            if mb <= max_video_mb:
                video = base64.b64encode(open(tmp, 'rb').read()).decode()
            else:
                logger.warning('viewer: the %.0f MB input clip is too large to embed; the page shows the sampled frames', mb)
            os.remove(tmp)
        else:
            logger.warning('viewer: could not cut the input clip (no ffmpeg?); the page shows the sampled frames')
    by_frame = json.load(open(os.path.join(out_dir, 'proposals', 'boxes.json')))['boxes_by_frame']
    by_frame = {int(f): v for f, v in by_frame.items()}
    labels = sorted({DISPLAY.get(b['label'], b['label']) for v in by_frame.values() for b in v})
    extra = [c for c in labels if c not in cats]
    colors = [cat_colors[cats.index(c)] if c in cats else golden(len(PALETTE) - 1 - len(cats) - extra.index(c)) for c in labels]
    dets = [[[labels.index(DISPLAY.get(b['label'], b['label']))] + [round(float(v), 4) for v in b['2dbox']] +
             [b.get('description', '')] for b in by_frame.get(i, [])] for i in range(len(frames))]
    small = [resize_to_height(f, height) for f in frames]
    return {'frames': [jpeg_b64(f) for f in small], 'w': small[0].shape[1], 'h': small[0].shape[0], 't': t, 'video': video,
            'fps': float(meta.get('fps', 3.0)), 'cats': labels, 'colors': colors,
            'counts': [sum(d[0] == j for ds in dets for d in ds) for j in range(len(labels))], 'dets': dets}


def write_page(rec, objects, path, name, max_pts=30000, frames=None, out_dir=None, link2d=False):
    """The viewer page for one video's objects. Returns the number of objects shown (those with a box).
    frames + out_dir (the run's output folder): the 2D strip on top (input clip, Gemma's boxes); link2d: a link to
    viewer_2d.html."""
    d = scene_data(rec, objects, name, max_pts=max_pts)
    d['ctx_keep'] = 50
    if frames is not None and out_dir is not None:
        d['strip'] = strip_data(out_dir, frames, d['cats'], d['cat_colors'])
    d['link2d'] = link2d
    page = PAGE.replace('__TITLE__', html.escape(name)).replace('__DATA__', json.dumps(d).replace('</', '<\\/'))
    with open(path, 'w') as f:
        f.write(page)
    return len(d['insts'])
