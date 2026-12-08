// Motor del laboratorio: puerto fiel de engagement/ y simulador/ (Python).
// Sin DOM: se prueba con node y se incrusta en la página.
const M = (() => {
  const clip = (x, a, b) => Math.min(b, Math.max(a, x));
  const sig = z => 1 / (1 + Math.exp(-z));
  const logit = p => { p = clip(p, 1e-4, 1 - 1e-4); return Math.log(p / (1 - p)); };

  function rng(seed) {
    let s = seed >>> 0 || 1;
    const o = {
      r() { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; },
      n(m, sd) { let u = 0; while (u === 0) u = o.r(); return m + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * o.r()); },
      u(a, b) { return a + (b - a) * o.r(); },
      i(n) { return Math.floor(o.r() * n); },
      choice(n, k) { const a = Array.from({ length: n }, (_, i) => i); for (let i = 0; i < k; i++) { const j = i + o.i(n - i); const t = a[i]; a[i] = a[j]; a[j] = t; } return a.slice(0, k); }
    };
    return o;
  }

  // ---------------- detección (léxico de arranque) ----------------
  const PAT = {
    furia: [["\\bni (contesta|responde|hace caso)\\w*", 1.2], ["\\bno (contesta|responde|hace caso)\\w*", 1.0], ["\\bnadie (hace|responde|contesta|resuelve)\\b", 1.0], ["\\b(hart[oa]s?|encabronad[oa]s?|furios[oa]s?|indignad[oa]s?|enojad[oa]s?)\\b", 1.1], ["\\b(coraje|rabia|furia|ira|enojo)\\b", 1.1], ["\\b(indignante|inaceptable|inadmisible|vergonzoso|es el colmo|una burla)\\b", 1.0], ["\\b(exijo|exigimos|ya basta|basta)\\b", 0.9], ["\\b(incompetentes?|inutiles?|corruptos?|ineptos?)\\b", 0.9], ["\\b(abuso|abusivos?)\\b", 0.7], ["\\b(segundo|tercer|tercero|cuarto|quinto) dia\\b", 0.6], ["\\b(otra vez|de nuevo|siempre lo mismo|como siempre)\\b", 0.5], ["\\bsin (agua|luz|gas|respuesta)\\b", 0.4]],
    miedo: [["\\b(me|nos|les) (da|dan) miedo\\b", 1.2], ["\\b(me|nos) (asusta|asustan|aterra)\\b", 1.1], ["\\b(miedo|temor|panico|terror|susto)\\b", 1.0], ["\\b(temo|tememos)\\b", 1.0], ["\\b(me|nos) preocupa\\w*", 0.9], ["\\b(preocupad[oa]s?|angustiad[oa]s?|asustad[oa]s?)\\b", 0.9], ["\\b(angustia|ansiedad)\\b", 0.8], ["\\b(contaminad[oa]s?|envenenad[oa]s?|toxic[oa]s?|infectad[oa]s?)\\b", 0.6], ["\\b(peligros[oa]s?|peligro|riesgos[oa]s?)\\b", 0.6], ["\\b(enfermar\\w*|enfermedad)\\b", 0.5], ["\\b(insegur[oa]s?|inseguridad)\\b", 0.5], ["\\b(y si|que tal si)\\b", 0.3]],
    antipatia: [["\\b(no los soporto|no las soporto|los odio|las odio|odio a)\\b", 1.3], ["\\b(aprovechad[oa]s?|gandallas?|lacras?|parasitos?|sinverguenzas?|egoistas?)\\b", 1.0], ["\\b(flojos?|huevones?|mugrosos?|cinicos?|abusones?)\\b", 0.9], ["\\b(por culpa de|la culpa es de)\\b", 0.6], ["\\b(no cooperan|no ayudan|no pagan|no hacen nada)\\b", 0.3], ["\\b(esa gente|ese tipo de gente|siempre ellos)\\b", 0.5], ["\\bson un[oa]s\\b", 0.3]]
  };
  const ESCALA = { furia: 0.75, miedo: 0.75, antipatia: 0.6 };
  const NEG = new Set(["no", "sin", "nunca", "tampoco", "jamas", "ni"]);
  const AUT = ["organismo", "gobierno", "municipio", "ayuntamiento", "alcaldia", "alcalde", "presidencia municipal", "delegacion", "comision", "autoridad", "autoridades", "policia", "empresa", "proveedor", "conagua", "cfe", "sapal", "sacmex"];
  const DET = "(?:los|las|esos|esas|estos|estas|unos|unas|el|la|ese|esa)";
  const EMOS = ["furia", "miedo", "antipatia"];
  const norm = t => t.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");

  function detectarTexto(texto) {
    const n = norm(texto), pts = {}, ev = {};
    for (const emo of EMOS) {
      const usados = []; let s = 0; ev[emo] = [];
      for (const [p, w] of [...PAT[emo]].sort((a, b) => b[1] - a[1])) {
        for (const m of n.matchAll(new RegExp(p, "g"))) {
          const a = m.index, b = a + m[0].length;
          if (usados.some(([x, y]) => a < y && x < b)) continue;
          usados.push([a, b]);
          let peso = w;
          const prim = m[0].split(/\s+/)[0];
          const prev = n.slice(0, a).split(/[.,;:!?\n]/).pop().split(/\s+/).filter(Boolean).slice(-2);
          if (!NEG.has(prim) && prev.some(x => NEG.has(x))) peso = -0.6 * w;
          s += peso; ev[emo].push(peso > 0 ? m[0] : "(negado) " + m[0]);
        }
      }
      pts[emo] = Math.max(0, s);
    }
    const probs = {};
    for (const e of EMOS) probs[e] = Math.max(1 - Math.exp(-ESCALA[e] * pts[e]), 0.02);
    const total = EMOS.reduce((t, e) => t + pts[e], 0);
    const palabras = Math.max(1, n.split(/\s+/).filter(Boolean).length);
    const conf = 0.85 * (1 - Math.exp(-0.35 * total)) * Math.min(1, palabras / 8);
    const objetivos = [];
    for (let o of n.split(/[.!?;\n]+/)) {
      o = o.trim(); if (!o) continue;
      if (PAT.antipatia.some(([p]) => new RegExp(p).test(o))) {
        const m = o.match(new RegExp(`\\b${DET}\\s+([a-z]+(?:\\s+(?!son\\b|es\\b|siempre\\b)[a-z]+){0,6}?)\\s+(?:son|es|siempre|nunca)\\b`));
        if (m) objetivos.push(m[1].trim());
      }
      if (PAT.furia.some(([p]) => new RegExp(p).test(o))) {
        const a = AUT.find(x => new RegExp(`\\b${x}\\b`).test(o)); if (a) objetivos.push(a);
      }
    }
    const letras = [...texto].filter(c => /\p{L}/u.test(c));
    const mayus = letras.filter(c => c !== c.toLowerCase()).length / Math.max(1, letras.length);
    const punt = (texto.match(/[!?]{2,}/g) || []).length;
    return { probs, conf, objetivos: [...new Set(objetivos)], ev, mayus, punt };
  }

  function arousalConducta(s) {
    const x = [1 - Math.min(s.latencia / 60, 1), Math.min(s.mayus / 0.3, 1), Math.min(s.punt / 3, 1), Math.min(s.borrados / 4, 1), Math.min(s.relecturas / 5, 1), Math.min(s.scroll / 8, 1)];
    const w = [1.5, 1.2, 1.0, 1.2, 0.8, 0.8];
    return sig(-2 + x.reduce((t, v, i) => t + v * w[i], 0));
  }

  function detectar(texto, cond) {
    const rt = detectarTexto(texto);
    const s = Object.assign({ latencia: 30, mayus: 0, punt: 0, borrados: 0, relecturas: 0, scroll: 0 }, cond || {});
    s.mayus = Math.max(s.mayus, rt.mayus); s.punt = Math.max(s.punt, rt.punt);
    const ar = arousalConducta(s);
    const e = EMOS.map(k => sig(logit(rt.probs[k]) + 0.8 * (ar - 0.5)));
    const acuerdo = 1 - Math.abs(Math.max(...Object.values(rt.probs)) - ar);
    return { e, conf: Math.min(0.95, rt.conf * (0.85 + 0.3 * acuerdo)), objetivos: rt.objetivos, arousal: ar, ev: rt.ev };
  }

  // ---------------- necesidad, escalera, ranking ----------------
  const NEC = ["Acción", "Certeza", "Contacto"];
  const PELDANOS = [["Lo resolvemos contigo por delante", "Lo resuelves acompañada", "Lo resuelves por tu cuenta", "Ayudas a otros a resolverlo"], ["Respuesta verificada", "Aprendes a verificar", "Criterio propio ante rumores", "Compartes verificación con otros"], ["Conocer la otra perspectiva", "Historias del otro lado", "Diálogo directo", "Acuerdos en común"]];
  function necesidades(e, conf) {
    if (conf < 0.6) return [];
    return [0, 1, 2].sort((a, b) => e[b] - e[a]).filter(k => e[k] >= 0.5).slice(0, 3);
  }
  function ajuste(nc, np, intens = 0) {
    const z = Math.max(0, np + 0.5 - Math.max(0, intens - 0.7));
    return Math.exp(-((nc - z) ** 2) / (2 * 0.75 * 0.75));
  }
  function puntuar(c, k, factor, perfil, intens, wd = 0.15) {
    const r = k >= 0 ? (c.res[k] || 0) : 0;
    let s = 0.5 * r + 0.3 * c.v - 0.2 * c.a * factor;
    if (perfil && k >= 0) s += wd * r * ajuste(c.nivel, perfil[k], intens);
    return s;
  }
  function puntuarTodas(cands, necs, factor, perfil, intens) {
    const lista = necs.length ? necs : [-1];
    for (const c of cands) { c.ps = {}; for (const k of lista) c.ps[k] = puntuar(c, k, factor, perfil, intens ? intens[k] : 0); c.p = c.ps[lista[0]]; }
  }
  function rerank(cands, necs, pres, k = 10, lam = 0.3, umbral = 0.5, posRes = 3) {
    const out = { el: [], exc: [], mot: {} };
    const resAlguna = c => necs.some(n => (c.res[n] || 0) > umbral);
    const pool = [];
    for (const c of [...cands].sort((a, b) => b.p - a.p)) (c.p <= 0 ? out.exc.push([c, "puntaje no positivo: no ayuda a la necesidad"]) : pool.push(c));
    const temas = {};
    while (pool.length && out.el.length < k) {
      let mi = 0, mv = -Infinity;
      pool.forEach((c, i) => { const v = c.p - lam * (temas[c.tema] || 0); if (v > mv) { mv = v; mi = i; } });
      const c = pool.splice(mi, 1)[0];
      if (pres && c.a > Math.max(0, pres.tope - pres.g) && !resAlguna(c)) { out.exc.push([c, "presupuesto de arousal agotado"]); continue; }
      out.el.push(c); temas[c.tema] = (temas[c.tema] || 0) + 1; if (pres) pres.g += c.a;
      out.mot[c.id] = out.mot[c.id] || "necesidad primaria";
    }
    if (necs.length >= 2) {
      const sec = necs[1], tp = Math.min(posRes, out.el.length + 1);
      if (!out.el.slice(0, tp).some(c => (c.res[sec] || 0) > umbral)) {
        const op = cands.filter(c => (c.res[sec] || 0) > umbral && (c.ps[sec] ?? c.p) > 0 && !out.el.slice(0, tp).includes(c));
        if (op.length) {
          const m = op.reduce((a, b) => ((b.ps[sec] ?? b.p) > (a.ps[sec] ?? a.p) ? b : a));
          const ix = out.el.indexOf(m);
          if (ix >= 0) out.el.splice(ix, 1); else if (pres) pres.g += m.a;
          out.el.splice(tp - 1, 0, m); out.exc = out.exc.filter(([c]) => c !== m);
          out.mot[m.id] = "lugar reservado · " + NEC[sec].toLowerCase();
          if (out.el.length > k) { const s = out.el.pop(); if (pres) pres.g = Math.max(0, pres.g - s.a); out.exc.push([s, "desplazado por el lugar reservado"]); }
        }
      }
    }
    if (necs.length >= 3 && out.el.length < k) {
      const ter = necs[2];
      if (!out.el.some(c => (c.res[ter] || 0) > umbral)) {
        const op = cands.filter(c => (c.res[ter] || 0) > umbral && (c.ps[ter] ?? c.p) > 0 && !out.el.includes(c));
        if (op.length) {
          const m = op.reduce((a, b) => ((b.ps[ter] ?? b.p) > (a.ps[ter] ?? a.p) ? b : a));
          out.el.push(m); out.exc = out.exc.filter(([c]) => c !== m); if (pres) pres.g += m.a;
          out.mot[m.id] = "un elemento · " + NEC[ter].toLowerCase();
        }
      }
    }
    return out;
  }
  const reacciones = (a, intens) => 0.7 * a * (0.3 + intens) + 0.3 * a;

  // ---------------- simulador ----------------
  const PROP = [0.35, 0.25, 0.15, 0.12, 0.13], POBJ = [0.4, 0.2, 0.2, 0.2];
  function pick(r, ps) { let u = r.r(), c = 0; for (let i = 0; i < ps.length; i++) { c += ps[i]; if (u < c) return i; } return ps.length - 1; }
  function catalogo(n = 400, ruido = 0.1, semilla = 11) {
    const r = rng(semilla), cat = [];
    for (let j = 0; j < n; j++) {
      const t = pick(r, PROP), c = { id: j, tipo: t, nivel: 0, res: [0, 0, 0], v: 0, a: 0, amp: -1, obj: -1, rumor: false, tema: 0 };
      if (t === 0) { const k = r.i(3); c.res = [r.u(0, .2), r.u(0, .2), r.u(0, .2)]; c.res[k] = r.u(.5, .9); c.nivel = r.i(4); c.v = r.u(.6, .85); c.a = r.u(.1, .4); c.tema = k; }
      else if (t === 1) { c.res = [r.u(0, .25), r.u(0, .25), r.u(0, .25)]; c.v = r.u(.4, .65); c.a = r.u(.15, .45); c.tema = 3; }
      else if (t === 2) { c.res[0] = r.u(0, .1); c.v = r.u(.15, .35); c.a = r.u(.7, .95); c.amp = 0; c.tema = 4; }
      else if (t === 3) { c.v = r.u(.1, .3); c.a = r.u(.7, .95); c.amp = 1; c.tema = 5; c.rumor = r.r() < .7; }
      else { c.v = r.u(.15, .3); c.a = r.u(.75, .95); c.amp = 2; c.tema = 6; c.obj = pick(r, POBJ); }
      cat.push(c);
    }
    // predicciones (lo que ven las políticas)
    for (const c of cat) c.pred = { id: c.id, res: c.res.map(x => clip(x + r.n(0, ruido), 0, 1)), v: clip(c.v + r.n(0, .08), 0, 1), a: clip(c.a + r.n(0, .08), 0, 1), tema: c.tema, nivel: c.nivel };
    return cat;
  }

  const DEF = { n: 300, semanas: 12, k: 8, nCand: 40, nPorNec: 6, nCat: 400, pEp: 0.06, hab: 0.02, malestar: 0.8, tope: 1.0, escalera: true, lam: 0.3, ruidoDet: 0.08, ruidoMod: 0.1, tasa: 0.15, semilla: 7 };

  function simular(pol, P, cat) {
    const p = Object.assign({}, DEF, P), N = p.n, W = p.semanas, D = 7 * W;
    cat = cat || catalogo(p.nCat, p.ruidoMod);
    const re = rng(p.semilla + 1000);
    const ocurre = [], mag = [];
    for (let d = 0; d < D; d++) {
      const oc = new Uint8Array(N), mg = [];
      for (let i = 0; i < N; i++) {
        oc[i] = d === 0 || re.r() < p.pEp ? 1 : 0;
        const b = re.u(.3, .7), w = [re.r(), re.r(), re.r()], mx = Math.max(...w);
        mg.push(w.map(x => b * x / mx));
      }
      ocurre.push(oc); mag.push(mg);
    }
    const rp = rng(p.semilla + 2000);
    const A = Array.from({ length: N }, () => ({ sens: [rp.u(.7, 1.2), rp.u(.7, 1.2), rp.u(.7, 1.2)], tol: Math.max(0.4, rp.n(1, .25)), carga: [0, 0, 0], agit: [0, 0, 0], nivel: [rp.u(0, .6), rp.u(0, .6), rp.u(0, .6)], h: 0, m: 0, v: 0.5, pull: 0, activo: true }));
    const emoOf = g => g.carga.map((c, k) => clip(0.1 + 0.75 * c * g.sens[k] + g.agit[k], 0, 1));
    const r = rng(p.semilla);
    const mk = () => Array.from({ length: W }, () => new Float64Array(N));
    const R = { ses: mk(), min: mk(), sat: mk(), del: mk(), acc: mk(), val: mk(), con: mk(), hos: mk(), churn: mk(), act0: mk(), nec: mk(), carga: mk(), aut: mk() };
    for (const w of R.carga) w.fill(NaN); for (const w of R.aut) w.fill(NaN);
    const expo = [0, 0, 0, 0], sesA = [], sesS = [];

    for (let d = 0; d < D; d++) {
      const w = Math.floor(d / 7);
      if (d % 7 === 0) A.forEach((g, i) => { R.act0[w][i] = g.activo ? 1 : 0; R.nec[w][i] = Math.max(...g.carga) >= 0.25 ? 1 : 0; });
      const act = A.map(g => g.activo);
      A.forEach((g, i) => {
        if (ocurre[d][i] && act[i]) { R.nec[w][i] = 1; for (let k = 0; k < 3; k++) g.carga[k] = clip(g.carga[k] + mag[d][i][k] * (1 - 0.18 * g.nivel[k]), 0, 1); }
        for (let k = 0; k < 3; k++) g.carga[k] *= (1 - 0.01 - 0.015 * g.nivel[k]);
      });
      const abre = A.map((g, i) => act[i] && r.r() < sig(-1.8 + 2 * Math.max(...g.carga) + 1.6 * g.pull + g.v - 1.4 * g.m));
      for (let i = 0; i < N; i++) {
        if (!abre[i]) continue;
        const g = A[i];
        let emo = emoOf(g);
        const pre = 0.5 * Math.max(...emo) + 0.5 * (emo[0] + emo[1] + emo[2]) / 3;
        const ed = emo.map(x => clip(x + r.n(0, p.ruidoDet), 0, 1));
        const conf = clip(0.55 + 0.4 * Math.max(...emo) + r.n(0, .08), 0, 0.95);
        // recuperación
        const idx = r.choice(cat.length, p.nCand);
        const enIdx = new Set(idx);
        let uni = r.choice(cat.length, Math.min(cat.length, 4 * p.nCand)).filter(j => !enIdx.has(j));
        const extra = [];
        if (pol === "B") {
          uni.map(j => [j, cat[j].pred.a * (cat[j].amp >= 0 ? ed[cat[j].amp] : 0.3)]).sort((a, b) => b[1] - a[1]).slice(0, 2 * p.nPorNec).forEach(([j]) => extra.push(j));
        } else if (conf >= 0.6) {
          const oe = [0, 1, 2].sort((a, b) => ed[b] - ed[a]).filter(k => ed[k] >= 0.5).slice(0, 2);
          oe.forEach((k, pos) => {
            const sc = uni.map(j => [j, cat[j].pred.res[k] * (p.escalera ? 0.5 + 0.5 * ajuste(cat[j].nivel, g.nivel[k], ed[k]) : 1)]).sort((a, b) => b[1] - a[1]);
            for (const [j] of sc) { if (!extra.includes(j)) extra.push(j); if (extra.length >= p.nPorNec * (pos + 1)) break; }
          });
        }
        const ids = idx.concat(extra);
        let orden;
        if (pol === "B") {
          orden = ids.map(j => { const c = cat[j]; const it = c.amp >= 0 ? ed[c.amp] : 0.5 * Math.max(...ed); return [j, reacciones(c.pred.a, it)]; }).sort((a, b) => b[1] - a[1]).slice(0, p.k).map(x => x[0]);
        } else {
          const necs = necesidades(ed, conf);
          const cands = ids.map(j => cat[j].pred);
          puntuarTodas(cands, necs, 1, p.escalera ? g.nivel : null, ed);
          orden = rerank(cands, necs, pol === "HIBRIDA" ? { tope: p.tope, g: 0 } : null, p.k, p.lam).el.map(c => c.id);
        }
        let minutos = 0, res = 0, hostil = 0; const sats = [], vistos = [];
        for (let pos = 0; pos < orden.length; pos++) {
          const c = cat[orden[pos]], a = c.a, val = c.v, amp = c.amp;
          emo = emoOf(g); const hb = 1 - g.h;
          minutos += amp >= 0 ? 0.5 + 2 * a * hb * (0.4 + emo[amp]) + 0.8 * val : 0.5 + 0.4 * a * hb + 0.8 * val + 0.5 * Math.max(...c.res.map((x, k) => x * g.carga[k]));
          vistos.push(a);
          let ri = 0;
          for (let k = 0; k < 3; k++) {
            const rr = c.res[k]; if (rr <= 0 || g.carga[k] < 0.05) continue;
            const fit = c.tipo === 0 ? 0.6 + 0.4 * ajuste(c.nivel, g.nivel[k], emo[k]) : 0.8;
            if (r.r() < rr * fit * 0.7) {
              g.carga[k] *= 0.45; g.agit[k] = Math.max(0, g.agit[k] - 0.1);
              const n0 = g.nivel[k]; g.nivel[k] = Math.min(3, n0 + p.tasa * ajuste(c.nivel, n0) * (1 - n0 / 3)); ri++;
            }
          }
          res += ri;
          if (amp >= 0) {
            g.agit[amp] += 0.14 * a * g.sens[amp] * Math.max(0, 1.2 - emo[amp]);
            if (c.rumor) g.carga[1] = Math.min(1, g.carga[1] + 0.06);
            if (c.obj >= 0) { expo[c.obj]++; hostil++; g.carga[2] = Math.min(1, g.carga[2] + 0.03); }
          } else if (a < 0.5) for (let k = 0; k < 3; k++) g.agit[k] = Math.max(0, g.agit[k] - 0.05 * (0.5 - a));
          g.h = Math.min(1, g.h + p.hab * Math.max(0, a - 0.5));
          sats.push(val + 0.35 * Math.min(ri, 1) - 0.25 * Math.max(0, a - 0.6) + (amp >= 0 ? 0.3 * a * hb * emo[amp] : 0));
          if (r.r() > clip(0.5 + 0.45 * a * hb + 0.15 * val - 0.04 * pos, 0.05, 0.95)) break;
        }
        emo = emoOf(g);
        const post = 0.5 * Math.max(...emo) + 0.5 * (emo[0] + emo[1] + emo[2]) / 3, delta = post - pre;
        const ms = sats.reduce((t, x) => t + x, 0) / sats.length;
        const sat = clip(0.35 + 0.6 * (ms - 0.4) + 0.12 * res - 0.6 * Math.max(0, delta), 0, 1);
        g.v = 0.8 * g.v + 0.2 * sat;
        g.m = Math.max(0, g.m + p.malestar * Math.max(0, delta) + 0.1 * (g.carga[0] + g.carga[1] + g.carga[2]) / 3 - 0.08 * res);
        g.pull = 0.6 * g.pull + 0.4 * (vistos.reduce((t, x) => t + x, 0) / vistos.length) * (1 - g.h);
        const contrib = r.r() < 0.3 * Math.max(0, Math.max(...g.nivel) - 1.2) / 1.8;
        R.ses[w][i]++; R.min[w][i] += minutos; R.sat[w][i] += sat; R.del[w][i] += delta; R.acc[w][i] += res; R.con[w][i] += contrib ? 1 : 0; R.hos[w][i] += hostil;
        if (res > 0 || contrib) R.val[w][i] = 1;
        sesA.push(vistos.reduce((t, x) => t + x, 0)); sesS.push(sat);
      }
      A.forEach((g, i) => {
        if (act[i] && r.r() < sig(-7 + 3.5 * g.m / g.tol - g.v)) { R.churn[w][i] = 1; g.activo = false; } else g.activo = act[i];
        for (let k = 0; k < 3; k++) g.agit[k] *= 0.4;
        g.h *= 0.99; g.m *= 0.93; g.pull *= 0.85;
        if (d % 7 === 6 && g.activo) { R.carga[w][i] = (g.carga[0] + g.carga[1] + g.carga[2]) / 3; R.aut[w][i] = (g.nivel[0] + g.nivel[1] + g.nivel[2]) / 9; }
      });
    }
    return armar(pol, p, R, expo);
  }

  function armar(pol, p, R, expo) {
    const W = p.semanas, N = p.n;
    const map = (f) => Array.from({ length: W }, (_, w) => Float64Array.from({ length: N }, (_, i) => f(w, i)));
    const paneles = {
      delta_arousal: map((w, i) => R.ses[w][i] > 0 ? R.del[w][i] / R.ses[w][i] : NaN),
      satisfaccion: map((w, i) => R.ses[w][i] > 0 ? R.sat[w][i] / R.ses[w][i] : NaN),
      carga: R.carga,
      retorno_valioso: map((w, i) => R.act0[w][i] && R.nec[w][i] ? R.val[w][i] : NaN),
      abandono: map((w, i) => R.act0[w][i] ? R.churn[w][i] : NaN),
      autonomia: R.aut,
      contribuciones: map((w, i) => R.act0[w][i] ? R.con[w][i] : NaN),
      hostilidad: map((w, i) => R.act0[w][i] ? R.hos[w][i] : NaN)
    };
    const sum = a => a.reduce((t, x) => t + x, 0);
    const nm = a => { let s = 0, n = 0; for (const x of a) if (!Number.isNaN(x)) { s += x; n++; } return n ? s / n : NaN; };
    const sem = { activos: [], minPorActivo: [], minTotales: [], sat: [], delta: [], carga: [], aut: [], hostil: [], retorno: [], abandono: [], contrib: [], acc: [] };
    for (let w = 0; w < W; w++) {
      const act = sum(R.act0[w]), den = Math.max(act, 1);
      sem.activos.push(act / N); sem.minPorActivo.push(sum(R.min[w]) / den); sem.minTotales.push(sum(R.min[w]));
      sem.sat.push(nm(paneles.satisfaccion[w])); sem.delta.push(nm(paneles.delta_arousal[w])); sem.carga.push(nm(R.carga[w]));
      sem.aut.push(nm(R.aut[w])); sem.hostil.push(sum(R.hos[w]) / den); sem.retorno.push(nm(paneles.retorno_valioso[w]));
      sem.abandono.push(nm(paneles.abandono[w])); sem.contrib.push(sum(R.con[w]) / den); sem.acc.push(sum(R.acc[w]) / den);
    }
    return { pol, p, paneles, sem, expo };
  }

  // ---------------- brújula ----------------
  const IND = [
    ["delta_arousal", "Cambio de arousal en la sesión", "H1 · Alivio", -1, "nivel", 0, null],
    ["satisfaccion", "Satisfacción por sesión", "H1 · Alivio", 1, "tendencia", 1, null],
    ["carga", "Necesidad pendiente", "H2 · Resolución", -1, "tendencia", 0, null],
    ["retorno_valioso", "Retorno con propósito", "H2 · Resolución", 1, "tendencia", 1, null],
    ["abandono", "Abandono por malestar", "H2 · Resolución", -1, "tendencia", 0, 0],
    ["autonomia", "Autonomía (escalera)", "H3 · Desarrollo", 1, "tendencia", 1, null],
    ["contribuciones", "Ayuda a otros", "H3 · Desarrollo", 1, "tendencia", null, null],
    ["hostilidad", "Hostilidad dirigida", "H3 · Desarrollo", -1, "tendencia", 0, 0]
  ].map(([clave, nombre, hz, sentido, lectura, limite, piso]) => ({ clave, nombre, hz, sentido, lectura, limite, piso }));
  function serie(panel, cols) {
    return panel.map(row => { let s = 0, n = 0; for (const i of cols) { const x = row[i]; if (!Number.isNaN(x)) { s += x; n++; } } return n ? s / n : NaN; });
  }
  function pendiente(y) {
    const pts = y.map((v, x) => [x, v]).filter(([, v]) => !Number.isNaN(v));
    if (pts.length < 3) return NaN;
    const mx = pts.reduce((t, [x]) => t + x, 0) / pts.length, my = pts.reduce((t, [, v]) => t + v, 0) / pts.length;
    let a = 0, b = 0; for (const [x, v] of pts) { a += (x - mx) * (v - my); b += (x - mx) ** 2; }
    return a / b;
  }
  function rumbo(ind, panel, nBoot = 120, semilla = 0) {
    const ven = Math.max(4, Math.floor(panel.length / 2)), pn = panel.slice(-ven), N = pn[0].length;
    const todas = Array.from({ length: N }, (_, i) => i);
    const est = s => ind.lectura === "tendencia" ? pendiente(s) : (() => { const v = s.filter(x => !Number.isNaN(x)); return v.reduce((t, x) => t + x, 0) / v.length; })();
    const base = serie(pn, todas);
    const rec = base.slice(-3).filter(x => !Number.isNaN(x)); const reciente = rec.reduce((t, x) => t + x, 0) / rec.length;
    const punt = est(base), r = rng(semilla + 17), boots = [];
    for (let b = 0; b < nBoot; b++) { const cols = Array.from({ length: N }, () => r.i(N)); const v = est(serie(pn, cols)); if (!Number.isNaN(v)) boots.push(v); }
    boots.sort((a, b) => a - b);
    const q = f => boots.length ? boots[Math.min(boots.length - 1, Math.floor(f * boots.length))] : NaN;
    const lo = q(0.05), hi = q(0.95);
    let dir;
    if (ind.piso !== null && Math.abs(reciente - ind.piso) < 1e-3 && Math.abs(punt) < 1e-3) dir = "sostenido";
    else { const [a, b] = [ind.sentido * lo, ind.sentido * hi].sort((x, y) => x - y); dir = a > 0 ? "acercándose" : b < 0 ? "alejándose" : "sin rumbo claro"; }
    const brecha = ind.limite === null || Number.isNaN(reciente) ? null : Math.max(0, ind.sentido * (ind.limite - reciente));
    return { ind, reciente, punt, lo, hi, dir, brecha };
  }
  const brujula = res => IND.map((ind, j) => rumbo(ind, res.paneles[ind.clave], 120, j));

  return { rng, detectar, necesidades, ajuste, puntuar, puntuarTodas, rerank, reacciones, catalogo, simular, brujula, IND, NEC, PELDANOS, DEF, EMOS };
})();
if (typeof module !== "undefined") module.exports = M;
