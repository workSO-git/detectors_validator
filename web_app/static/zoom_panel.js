// Zoom label output (model "Zoom Label Reader"): the separate field under the toolbar.
// app.js calls ZoomPanel.update(zoom, frameIdx, totalFrames) for every video frame and ZoomPanel.show(zoom) for a photo.
(function () {
    const CAM = { zoom: 'ЗУМ', wide: 'ШИРОК', ir: 'ІЧ', night: 'НІЧ' };
    const COL = { zoom: '#50dc50', wide: '#ffdc00', ir: '#ff5050', night: '#ff50ff' };
    const el = (id) => document.getElementById(id);

    let series = new Map();     // frame -> {v, raw, p, cam, layout}
    let total = 0;
    let lastDraw = 0;

    function fmt(v) { return v == null ? '—' : (Number.isInteger(v) ? v.toFixed(0) : v.toFixed(1)); }

    function panelOn(on) { const p = el('zoom-panel'); if (p) p.style.display = on ? 'flex' : 'none'; }

    function fill(z) {
        el('zp-value').textContent = z && z.value != null ? fmt(z.value) + '×' : '—';
        el('zp-value').style.color = z && z.value != null ? COL.zoom : 'var(--muted)';
        el('zp-raw').textContent = z && z.raw != null ? fmt(z.raw) + '×' : '—';
        el('zp-p').textContent = z && z.p != null ? z.p.toFixed(3) : '—';
        el('zp-p').style.color = z && z.p != null ? (z.p >= 0.99 ? 'var(--green)' : z.p >= 0.8 ? '#d29922' : '#f85149') : '';
        el('zp-layout').textContent = z && z.layout ? z.layout : 'мітки нема';
        const labs = (z && z.labels) || [];
        el('zp-labels').innerHTML = labs.length ? labs.map(l =>
            `<span class="zp-chip" style="border-color:${COL[l.camera] || '#888'};color:${COL[l.camera] || '#ccc'}">` +
            `${CAM[l.camera] || l.camera} ${fmt(l.value)}× <small>${l.slot} · p ${l.p.toFixed(2)}</small></span>`).join('')
            : '<span class="zp-none">мітку не знайдено на цьому кадрі</span>';
        const cams = (z && z.cameras) || {};
        el('zp-cams').textContent = Object.keys(cams).length
            ? Object.entries(cams).map(([c, v]) => `${CAM[c] || c} ${fmt(v)}×`).join('  ·  ') : '—';
        el('zp-stale').style.display = z && z.stale_frames > 0 ? 'inline' : 'none';
        if (z && z.stale_frames > 0) el('zp-stale').textContent = `тримаю останнє: ${z.stale_frames} кадр. без мітки`;
        const g = z && z.generator, ge = el('zp-gen');
        if (ge) {
            ge.style.display = g ? 'block' : 'none';
            if (g) {
                ge.className = 'zp-sub zp-gen ' + (g.state || '');
                ge.textContent = ({ running: '⏳ генератор шаблону: ', done: '✔ генератор шаблону: ',
                    failed: '✖ генератор шаблону: ', needs_model: '⚠ генератор шаблону: ' }[g.state] || '') + (g.message || '');
                ge.title = g.message || '';
            }
        }
    }

    function draw() {
        const cv = el('zp-chart');
        if (!cv) return;
        const w = cv.clientWidth, h = cv.clientHeight;
        if (cv.width !== w) cv.width = w;
        if (cv.height !== h) cv.height = h;
        const g = cv.getContext('2d');
        g.clearRect(0, 0, w, h);
        const pts = [...series.entries()].filter(([, s]) => s.v != null).sort((a, b) => a[0] - b[0]);
        const n = total || (pts.length ? pts[pts.length - 1][0] : 1);
        const vmax = Math.max(2, ...pts.map(([, s]) => s.v), ...pts.map(([, s]) => s.raw || 0));
        const ly = (v) => h - 4 - (Math.log(v) / Math.log(vmax)) * (h - 12);   // log scale: 1x at the bottom
        g.strokeStyle = 'rgba(255,255,255,0.08)';
        g.fillStyle = 'rgba(255,255,255,0.35)';
        g.font = '9px sans-serif';
        [1, 2, 5, 10, 20, 50].filter(v => v <= vmax).forEach(v => {
            g.beginPath(); g.moveTo(0, ly(v)); g.lineTo(w, ly(v)); g.stroke();
            g.fillText(v + '×', 2, ly(v) - 2);
        });
        // raw readings: dots (red when unsure), steady value: line
        for (const [f, s] of pts) {
            if (s.raw == null) continue;
            g.fillStyle = s.p >= 0.99 ? 'rgba(80,220,80,0.35)' : 'rgba(248,81,73,0.8)';
            g.fillRect((f / n) * w - 1, ly(s.raw) - 1, 2, 2);
        }
        g.strokeStyle = COL.zoom;
        g.lineWidth = 1.5;
        g.beginPath();
        let prev = null;
        for (const [f, s] of pts) {
            const x = (f / n) * w, y = ly(s.v);
            if (prev == null || f - prev > 60) g.moveTo(x, y); else g.lineTo(x, y);
            prev = f;
        }
        g.stroke();
        if (window.__zpCur != null) {
            g.strokeStyle = 'rgba(88,166,255,0.9)';
            g.beginPath(); g.moveTo((window.__zpCur / n) * w, 0); g.lineTo((window.__zpCur / n) * w, h); g.stroke();
        }
    }

    function changes() {
        const pts = [...series.entries()].filter(([, s]) => s.v != null).sort((a, b) => a[0] - b[0]);
        const out = [];
        for (const [f, s] of pts) {
            const last = out[out.length - 1];
            if (last && last.v === s.v && f - last.to <= 60) { last.to = f; last.n++; if (s.p != null && s.p < 0.99) last.unsure++; }
            else out.push({ from: f, to: f, v: s.v, n: 1, unsure: s.p != null && s.p < 0.99 ? 1 : 0 });
        }
        return out;
    }

    function log() {
        const box = el('zp-log');
        const c = changes();
        box.innerHTML = c.slice(-40).reverse().map(r =>
            `<div class="zp-row" data-f="${r.from}"><span>${r.from}–${r.to}</span><b>${fmt(r.v)}×</b>` +
            `<span class="zp-muted">${r.n} кадр.${r.unsure ? ` · ${r.unsure} непевн.` : ''}</span></div>`).join('')
            || '<div class="zp-muted">ще нічого</div>';
    }

    function csv() {
        const rows = [['frame', 'zoom_steady', 'zoom_raw', 'p', 'camera', 'layout']];
        [...series.entries()].sort((a, b) => a[0] - b[0]).forEach(([f, s]) =>
            rows.push([f, s.v ?? '', s.raw ?? '', s.p ?? '', s.cam ?? '', s.layout ?? '']));
        const blob = new Blob([rows.map(r => r.join(',')).join('\n')], { type: 'text/csv' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'zoom_' + (document.getElementById('current-name')?.textContent || 'video').replace(/[^\w.-]+/g, '_') + '.csv';
        a.click();
        URL.revokeObjectURL(a.href);
    }

    window.ZoomPanel = {
        reset() { series = new Map(); total = 0; window.__zpCur = null; if (el('zp-log')) { log(); draw(); } },
        update(z, frameIdx, totalFrames) {
            if (z === undefined || z === null) { panelOn(false); return; }
            panelOn(true);
            if (totalFrames) total = totalFrames;
            fill(z);
            if (frameIdx != null) {
                window.__zpCur = frameIdx;
                series.set(frameIdx, { v: z.value, raw: z.raw, p: z.p, cam: z.camera, layout: z.layout });
                const now = performance.now();
                if (now - lastDraw > 200) { lastDraw = now; draw(); log(); }
            }
        },
        show(z) { if (!z) { panelOn(false); return; } panelOn(true); fill(z); },
    };

    document.addEventListener('DOMContentLoaded', () => {
        const b = el('zp-csv'); if (b) b.addEventListener('click', csv);
        const r = el('zp-clear'); if (r) r.addEventListener('click', () => window.ZoomPanel.reset());
        const lg = el('zp-log');
        if (lg) lg.addEventListener('click', (e) => {     // a row -> seek there
            const row = e.target.closest('.zp-row');
            if (row && window.__zpSeek) window.__zpSeek(parseInt(row.dataset.f, 10));
        });
        window.addEventListener('resize', draw);
    });
})();
