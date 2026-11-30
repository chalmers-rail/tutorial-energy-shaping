"""
Lightweight in-browser animation of a pendulum trajectory for Jupyter.

Instead of rendering every frame with matplotlib (slow), the precomputed
trajectory is embedded as data and drawn on an HTML canvas by a few lines of
JavaScript. Displaying it is instant and supports play/pause and scrubbing.
"""
import json
import uuid

import numpy as np


class PendulumAnimation:
    def __init__(self, T, X, length, fps=50):
        T = np.asarray(T, dtype=float)
        X = np.asarray(X, dtype=float)
        dt = T[1] - T[0] if len(T) > 1 else 1.0 / fps
        stride = max(1, int(round(1.0 / (fps * dt))))
        self.t = T[::stride]
        self.pos = X[::stride, 0]
        self.vel = X[::stride, 1]
        self.length = float(length)

    def to_html(self):
        uid = "pend_" + uuid.uuid4().hex[:8]
        data = json.dumps({
            "t": np.round(self.t, 4).tolist(),
            "q": np.round(self.pos, 5).tolist(),
            "v": np.round(self.vel, 5).tolist(),
            "l": self.length,
        })
        return _TEMPLATE.replace("__ID__", uid).replace("__DATA__", data)

    # allow `anim`, `HTML(anim.to_jshtml())` and `HTML(anim.to_html5_video())` in notebook cells
    to_jshtml = to_html
    to_html5_video = to_html

    def _repr_html_(self):
        return self.to_html()


_TEMPLATE = """
<div id="__ID__" style="font-family:sans-serif;font-size:13px;color:#000;background:#fff;display:inline-block;padding:6px">
  <canvas width="900" height="420" style="max-width:100%"></canvas>
  <div style="display:flex;align-items:center;gap:8px">
    <button class="play" style="width:70px">Play</button>
    <input class="slider" type="range" min="0" value="0" style="flex:1">
    <span class="time" style="width:80px;text-align:right">t = 0.00 s</span>
  </div>
</div>
<script>
(function() {
  const d = __DATA__;
  const root = document.getElementById("__ID__");
  const cv = root.querySelector("canvas"), ctx = cv.getContext("2d");
  const btn = root.querySelector(".play"), sl = root.querySelector(".slider"), tl = root.querySelector(".time");
  const N = d.t.length; sl.max = N - 1;
  const W = cv.width, H = cv.height, P = 50, pw = W/2 - P - 20, ph = H - 2*P;
  const L = 1.5 * d.l;
  // axes: [x0 (canvas px), xmin, xmax, ymin, ymax]
  const axA = [P, -L, L, -L, L], axB = [W/2 + P, -Math.PI, 2*Math.PI, -10, 10];
  const tx = (a, x) => a[0] + (x - a[1]) / (a[2] - a[1]) * pw;
  const ty = (a, y) => P + (a[4] - y) / (a[4] - a[3]) * ph;

  function axes(a, xl, yl) {
    ctx.strokeStyle = "#000"; ctx.lineWidth = 1; ctx.strokeRect(a[0], P, pw, ph);
    ctx.fillStyle = "#000"; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const x = a[1] + i*(a[2]-a[1])/4, y = a[3] + i*(a[4]-a[3])/4;
      ctx.fillText(x.toFixed(2), tx(a, x), P + ph + 16);
      ctx.textAlign = "right"; ctx.fillText(y.toFixed(2), a[0] - 4, ty(a, y) + 4); ctx.textAlign = "center";
      ctx.strokeStyle = "#ddd"; ctx.beginPath();
      ctx.moveTo(tx(a, x), P); ctx.lineTo(tx(a, x), P + ph);
      ctx.moveTo(a[0], ty(a, y)); ctx.lineTo(a[0] + pw, ty(a, y)); ctx.stroke();
    }
    ctx.fillText(xl, a[0] + pw/2, H - 8);
    ctx.save(); ctx.translate(a[0] - 40, P + ph/2); ctx.rotate(-Math.PI/2); ctx.fillText(yl, 0, 0); ctx.restore();
  }

  function draw(k) {
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
    axes(axA, "x position [m]", "y position [m]");
    axes(axB, "angle [rad]", "velocity [rad/s]");
    // pendulum
    const ex = d.l * Math.sin(d.q[k]), ey = -d.l * Math.cos(d.q[k]);
    ctx.strokeStyle = "#000"; ctx.lineWidth = 5; ctx.beginPath();
    ctx.moveTo(tx(axA, 0), ty(axA, 0)); ctx.lineTo(tx(axA, ex), ty(axA, ey)); ctx.stroke();
    ctx.fillStyle = "blue"; ctx.beginPath(); ctx.arc(tx(axA, ex), ty(axA, ey), 14, 0, 2*Math.PI); ctx.fill();
    // phase space trace
    ctx.save(); ctx.beginPath(); ctx.rect(axB[0], P, pw, ph); ctx.clip();
    ctx.strokeStyle = "blue"; ctx.lineWidth = 1; ctx.beginPath();
    for (let i = 0; i <= k; i++) {
      const x = tx(axB, d.q[i]), y = ty(axB, d.v[i]);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke(); ctx.restore();
    sl.value = k; tl.textContent = "t = " + d.t[k].toFixed(2) + " s";
  }

  let playing = false, k = 0, t0 = 0, k0 = 0;
  function tick(now) {
    if (!playing) return;
    const target = d.t[k0] + (now - t0) / 1000;
    while (k < N - 1 && d.t[k + 1] <= target) k++;
    draw(k);
    if (k >= N - 1) { playing = false; btn.textContent = "Play"; return; }
    requestAnimationFrame(tick);
  }
  btn.onclick = () => {
    playing = !playing; btn.textContent = playing ? "Pause" : "Play";
    if (playing) { if (k >= N - 1) k = 0; k0 = k; t0 = performance.now(); requestAnimationFrame(tick); }
  };
  sl.oninput = () => { k = +sl.value; k0 = k; t0 = performance.now(); draw(k); };
  draw(0);
})();
</script>
"""
