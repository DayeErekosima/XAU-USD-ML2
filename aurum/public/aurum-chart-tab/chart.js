/* Canvas chart: candles, axes, crosshair, price levels, drawings, pan and zoom.
   Drawings are stored in (time, price) so they stay put across zoom and timeframe. */
window.AurumChart = class {
  constructor(canvas, {onHover, onChange, onSelect}) {
    Object.assign(this, {cv: canvas, g: canvas.getContext('2d'), onHover, onChange, onSelect,
      data: [], drawings: [], ruleMarkers: [], ruleZones: [], showRules: true,
      tool: 'cursor', line: false, sma: false,
      bar: 6, offset: 12, yZoom: 1, yShift: 0, mouse: null, drag: null, draft: null, dp: 2});
    this.AW = 70; this.AH = 26;
    canvas.addEventListener('pointerdown', e => this.down(e));
    canvas.addEventListener('pointermove', e => this.move(e));
    canvas.addEventListener('pointerup', () => this.up());
    canvas.addEventListener('pointercancel', () => this.up());
    canvas.addEventListener('pointerleave', () => { this.mouse = null; this.onHover(null); this.draw(); });
    canvas.addEventListener('wheel', e => this.wheel(e), {passive: false});
    canvas.addEventListener('dblclick', () => { this.yZoom = 1; this.yShift = 0; this.draw(); });
    canvas.addEventListener('contextmenu', e => {
      e.preventDefault();
      const r = canvas.getBoundingClientRect();
      this.deleteNear(e.clientX - r.left, e.clientY - r.top);
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  deleteNear(px, py) {
    if (!this.drawings.length || this.data.length < 2) return false;
    this.scale();
    const ptSegDist = (x, y, x1, y1, x2, y2) => {
      const dx = x2 - x1, dy = y2 - y1, l2 = dx*dx + dy*dy;
      if (l2 === 0) return Math.hypot(x - x1, y - y1);
      const t = Math.max(0, Math.min(1, ((x - x1)*dx + (y - y1)*dy) / l2));
      return Math.hypot(x - (x1 + t*dx), y - (y1 + t*dy));
    };
    for (let i = this.drawings.length - 1; i >= 0; i--) {
      const d = this.drawings[i];
      const x1 = this.x(this.indexOf(d.a.t)), y1 = this.y(d.a.p);
      const x2 = this.x(this.indexOf(d.b.t)), y2 = this.y(d.b.p);
      let hit = false;
      if (d.type === 'level') hit = Math.abs(py - y1) <= 10;
      else if (d.type === 'rect') {
        const minX = Math.min(x1, x2), maxX = Math.max(x1, x2);
        const minY = Math.min(y1, y2), maxY = Math.max(y1, y2);
        hit = px >= minX - 6 && px <= maxX + 6 && py >= minY - 6 && py <= maxY + 6;
      } else {
        hit = ptSegDist(px, py, x1, y1, x2, y2) <= 14;
      }
      if (hit) {
        this.drawings.splice(i, 1);
        this.onChange();
        this.draw();
        return true;
      }
    }
    return false;
  }
  setData(data, dp) {
    this.data = data; this.dp = dp; this.offset = 12; this.yZoom = 1; this.yShift = 0; this.draw();
  }
  setRules(markers, zones) {
    this.ruleMarkers = Array.isArray(markers) ? markers : [];
    this.ruleZones = Array.isArray(zones) ? zones : [];
    this.draw();
  }
  ruleAtBar(bar) {
    if (!bar || !this.showRules || !this.ruleMarkers.length || this.data.length < 2) return null;
    const step = Math.abs(this.data[this.data.length - 1].t - this.data[this.data.length - 2].t) || 3600000;
    const windowMs = Math.max(step, 3600000);
    for (const m of this.ruleMarkers) {
      if (m.t >= bar.t && m.t < bar.t + windowMs) return m;
      if (bar.t >= m.t && bar.t < m.t + 3600000) return m;
    }
    return null;
  }
  show(bars) {                       // fit roughly this many bars on screen
    this.bar = Math.max(.4, Math.min(40, (this.cv.clientWidth - this.AW) / (bars + 12)));
    this.offset = 12; this.yZoom = 1; this.yShift = 0; this.draw();
  }
  // index <-> x, price <-> y, time <-> index
  x(i) { return this.W - (this.data.length - 1 - i + this.offset) * this.bar; }
  idx(x) { return this.data.length - 1 + this.offset - (this.W - x) / this.bar; }
  y(p) { return (this.max - p) / (this.max - this.min) * this.H; }
  price(y) { return this.max - y / this.H * (this.max - this.min); }
  timeAt(i) {
    const d = this.data, n = d.length - 1, step = d[n].t - d[n-1].t;
    if (i <= 0) return d[0].t + i*step;
    if (i >= n) return d[n].t + (i-n)*step;
    const a = Math.floor(i); return d[a].t + (d[a+1].t - d[a].t) * (i-a);
  }
  indexOf(t) {
    const d = this.data, n = d.length - 1, step = d[n].t - d[n-1].t;
    if (t <= d[0].t) return (t - d[0].t) / step;
    if (t >= d[n].t) return n + (t - d[n].t) / step;
    let lo = 0, hi = n;
    while (hi - lo > 1) { const m = (lo+hi) >> 1; d[m].t <= t ? lo = m : hi = m; }
    return lo + (t - d[lo].t) / (d[hi].t - d[lo].t);
  }
  scale() {
    this.W = this.cv.clientWidth - this.AW; this.H = this.cv.clientHeight - this.AH;
    const from = Math.max(0, Math.floor(this.idx(0))), to = Math.min(this.data.length-1, Math.ceil(this.idx(this.W)));
    let lo = Infinity, hi = -Infinity;
    for (let i = from; i <= to; i++) { lo = Math.min(lo, this.data[i].l); hi = Math.max(hi, this.data[i].h); }
    const mid = (hi+lo)/2, half = (hi-lo)/2 * 1.18 * this.yZoom || 1;
    this.min = mid - half + this.yShift; this.max = mid + half + this.yShift;
  }
  draw() {
    const {cv, g, data} = this, w = cv.clientWidth, h = cv.clientHeight, r = devicePixelRatio || 1;
    if (!w || !h || data.length < 2) return;     // hidden tab: nothing to draw
    cv.width = w*r; cv.height = h*r; g.setTransform(r,0,0,r,0,0);
    this.scale();
    const {W, H} = this;
    g.fillStyle = '#0f0f0f'; g.fillRect(0,0,w,h);
    g.font = '12px -apple-system, "Trebuchet MS", sans-serif'; g.textBaseline = 'middle';
    // grid and price labels
    const raw = (this.max-this.min) / Math.max(2, H/45), mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1,2,2.5,5,10].find(m => m*mag >= raw) * mag;
    for (let p = Math.ceil(this.min/step)*step; p < this.max; p += step) {
      this.seg(0, this.y(p), W, this.y(p), '#1b1b1b');
      g.fillStyle = '#b2b5be'; g.fillText(p.toFixed(this.dp), W+8, this.y(p));
    }
    // time labels
    const every = Math.ceil(90/this.bar), daily = data[1].t - data[0].t >= 86400000;
    g.textAlign = 'center';
    for (let i = Math.max(0, Math.ceil(this.idx(20)/every)*every); i < data.length && this.x(i) < W-20; i += every) {
      this.seg(this.x(i), 0, this.x(i), H, '#1b1b1b');
      g.fillStyle = '#b2b5be';
      const d = new Date(data[i].t);
      const day = d.toLocaleDateString('en-GB', {day:'numeric', month:'short', timeZone:'Europe/London'});
      const time = d.toLocaleTimeString('en-GB', {hour:'2-digit', minute:'2-digit', timeZone:'Europe/London'});
      g.fillText(daily || this.bar*every > 300 ? day : `${day} ${time}`, this.x(i), H+13);
    }
    g.textAlign = 'left';
    g.save(); g.beginPath(); g.rect(0,0,W,H); g.clip();
    const from = Math.max(0, Math.floor(this.idx(0))), to = Math.min(data.length-1, Math.ceil(this.idx(W)));
    const bw = Math.max(1, Math.floor(this.bar*.7));
    if (this.showRules && this.ruleZones.length) {
      for (const z of this.ruleZones) {
        const yTop = this.y(z.high), yBot = this.y(z.low);
        if (yBot < 0 || yTop > H) continue;
        const isSup = z.type === 'support';
        g.fillStyle = isSup ? 'rgba(8,153,129,0.07)' : 'rgba(242,54,69,0.07)';
        g.fillRect(0, yTop, W, Math.max(2, yBot - yTop));
        g.save();
        g.setLineDash([4, 4]);
        g.strokeStyle = isSup ? 'rgba(8,153,129,0.35)' : 'rgba(242,54,69,0.35)';
        g.lineWidth = 1;
        g.beginPath(); g.moveTo(0, yTop); g.lineTo(W, yTop); g.moveTo(0, yBot); g.lineTo(W, yBot); g.stroke();
        g.restore();
        g.fillStyle = isSup ? 'rgba(8,153,129,0.65)' : 'rgba(242,54,69,0.65)';
        g.font = '10px -apple-system, "Trebuchet MS", sans-serif';
        g.fillText(`${z.tf} ${isSup ? 'SUP' : 'RES'}`, 8, yTop - 6);
        g.font = '12px -apple-system, "Trebuchet MS", sans-serif';
      }
    }
    for (const d of this.drawings) if (d.type === 'rect') this.shape(d);
    if (this.line) {
      g.beginPath();
      for (let i = from; i <= to; i++) g.lineTo(this.x(i), this.y(data[i].c));
      g.strokeStyle = '#2962ff'; g.lineWidth = 2; g.stroke();
    } else for (let i = from; i <= to; i++) {
      const k = data[i], x = Math.round(this.x(i)), col = k.c >= k.o ? '#089981' : '#f23645';
      g.fillStyle = col;
      g.fillRect(x, this.y(k.h), 1, this.y(k.l)-this.y(k.h));
      g.fillRect(x - Math.floor(bw/2), this.y(Math.max(k.o,k.c)), bw, Math.max(1, Math.abs(this.y(k.o)-this.y(k.c))));
    }
    if (this.sma) {
      g.beginPath(); let sum = 0;
      for (let s = Math.max(0, from-19), i = s; i <= to; i++) {
        sum += data[i].c;
        if (i >= s+20) sum -= data[i-20].c;
        if (i >= 19 && i >= from) g.lineTo(this.x(i), this.y(sum/20));
      }
      g.strokeStyle = '#f5a623'; g.lineWidth = 1.5; g.stroke();
    }
    if (this.showRules && this.ruleMarkers.length) {
      for (const rm of this.ruleMarkers) {
        const idx = Math.round(this.indexOf(rm.t));
        if (idx < from - 1 || idx > to + 1 || !data[idx]) continue;
        const k = data[idx];
        const cx = this.x(idx);
        const isBuy = rm.side === 'BUY';
        const isFired = rm.status === 'FIRED';
        const col = isBuy ? '#089981' : '#f23645';
        const sz = isFired ? 6 : 5.5;
        const tipY = isBuy ? (this.y(k.l) + 14) : (this.y(k.h) - 14);

        g.save();
        g.beginPath();
        if (isBuy) {
          g.moveTo(cx, tipY - sz);
          g.lineTo(cx - sz, tipY + sz);
          g.lineTo(cx + sz, tipY + sz);
        } else {
          g.moveTo(cx, tipY + sz);
          g.lineTo(cx - sz, tipY - sz);
          g.lineTo(cx + sz, tipY - sz);
        }
        g.closePath();

        if (isFired) {
          g.fillStyle = col;
          g.fill();
        } else {
          g.fillStyle = '#0f0f0f';
          g.fill();
          g.strokeStyle = col;
          g.lineWidth = 1.6;
          g.stroke();
        }
        g.restore();
      }
    }
    for (const d of this.drawings) if (d.type !== 'rect') this.shape(d);
    if (this.draft) this.shape(this.draft);
    g.restore();
    this.seg(W,0,W,h,'#2e2e2e'); this.seg(0,H,w,H,'#2e2e2e');
    for (const d of this.drawings) if (d.type === 'level') this.tag(d.a.p, '#388e3c');
    const last = data[data.length-1].c;
    g.setLineDash([1,3]); this.seg(0,this.y(last),W,this.y(last), '#089981'); g.setLineDash([]);
    this.tag(last, '#089981');
    const m = this.mouse;
    if (m && m.x < W && m.y < H) {
      g.setLineDash([5,4]); this.seg(m.x,0,m.x,H,'#777'); this.seg(0,m.y,W,m.y,'#777'); g.setLineDash([]);
      this.tag(this.price(m.y), '#363a45');
    }
  }
  seg(x1,y1,x2,y2,col) {
    const g = this.g; g.strokeStyle = col; g.lineWidth = 1; g.beginPath();
    g.moveTo(Math.round(x1)+.5, Math.round(y1)+.5); g.lineTo(Math.round(x2)+.5, Math.round(y2)+.5); g.stroke();
  }
  tag(p, col) {
    const y = this.y(p); if (y < 0 || y > this.H) return;
    this.g.fillStyle = col; this.g.fillRect(this.W+1, y-10, this.AW-1, 20);
    this.g.fillStyle = '#fff'; this.g.fillText(p.toFixed(this.dp), this.W+8, y);
  }
  shape(d) {
    const g = this.g, x1 = this.x(this.indexOf(d.a.t)), y1 = this.y(d.a.p);
    const x2 = this.x(this.indexOf(d.b.t)), y2 = this.y(d.b.p);
    if (d.type === 'level') return this.seg(0,y1,this.W,y1,'#388e3c');
    if (d.type === 'rect') {
      g.fillStyle = 'rgba(41,60,255,.10)'; g.fillRect(x1,y1,x2-x1,y2-y1);
      g.strokeStyle = '#1b1bd6'; g.lineWidth = 1; g.strokeRect(x1,y1,x2-x1,y2-y1); return;
    }
    g.strokeStyle = '#2962ff'; g.lineWidth = 2; g.beginPath(); g.moveTo(x1,y1); g.lineTo(x2,y2); g.stroke();
    if (d.type === 'measure') {
      const diff = d.b.p - d.a.p;
      g.fillStyle = '#fff';
      g.fillText(`${diff.toFixed(this.dp)} (${(diff/d.a.p*100).toFixed(2)}%)`, x2+8, y2);
    }
  }
  pos(e) { const b = this.cv.getBoundingClientRect(); return {x: e.clientX-b.left, y: e.clientY-b.top}; }
  point(m) { return {t: this.timeAt(this.idx(m.x)), p: this.price(m.y)}; }
  markerNear(px, py) {
    if (!this.showRules || !this.ruleMarkers.length || this.data.length < 2) return null;
    this.scale();
    for (const rm of this.ruleMarkers) {
      const idx = Math.round(this.indexOf(rm.t));
      const k = this.data[idx];
      if (!k) continue;
      const cx = this.x(idx);
      const isBuy = rm.side === 'BUY';
      const tipY = isBuy ? (this.y(k.l) + 14) : (this.y(k.h) - 14);
      const hitArrow = Math.hypot(px - cx, py - tipY) <= 16;
      const hitCandle = Math.abs(px - cx) <= Math.max(8, this.bar * 0.6) && py >= this.y(k.h) - 8 && py <= this.y(k.l) + 8;
      if (hitArrow || hitCandle) return rm;
    }
    return null;
  }
  down(e) {
    const m = this.pos(e); this.cv.setPointerCapture(e.pointerId);
    if (m.x > this.W) this.drag = {axis: true, ...m, zoom: this.yZoom};
    else if (this.tool === 'cursor') {
      if (this.onSelect && e.button === 0) {
        const hit = this.markerNear(m.x, m.y);
        this.onSelect(hit);
      }
      this.drag = {...m, offset: this.offset, shift: this.yShift};
    }
    else if (this.tool === 'level') { this.drawings.push({type:'level', a:this.point(m), b:this.point(m)}); this.done(); }
    else this.draft = {type: this.tool, a: this.point(m), b: this.point(m)};
    this.draw();
  }
  move(e) {
    const m = this.mouse = this.pos(e), d = this.drag;
    if (d && d.axis) this.yZoom = Math.max(.1, Math.min(10, d.zoom * Math.exp((m.y-d.y)/200)));
    else if (d) {
      this.offset = this.clamp(d.offset - (m.x-d.x)/this.bar);
      this.yShift = d.shift + (m.y-d.y)/this.H * (this.max-this.min);
    }
    if (this.draft) this.draft.b = this.point(m);
    this.draw();
    const i = Math.round(this.idx(m.x));
    this.onHover(this.data[i] || null);
  }
  up() {
    this.drag = null;
    if (!this.draft) return;
    const kind = this.draft.type;
    if (kind !== 'measure') { this.drawings.push(this.draft); this.draft = null; }
    this.done(); this.draw();
  }
  done() { const k = this.tool; this.tool = 'cursor'; this.onChange(k); }
  clamp(o) { return Math.max(-(this.data.length-10), Math.min(o, this.W/this.bar - 10)); }
  wheel(e) {
    e.preventDefault(); this.draft = null;
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) this.offset = this.clamp(this.offset + e.deltaX/this.bar);
    else {
      const x = this.pos(e).x, at = this.idx(x);
      this.bar = Math.max(.4, Math.min(40, this.bar * Math.exp(-e.deltaY/500)));
      this.offset = this.clamp((this.W-x)/this.bar + at - (this.data.length-1));
    }
    this.draw();
  }
};
