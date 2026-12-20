"""Export the best evolved rule of each target into a single self-contained HTML page
(demo/index.html) that runs the NCA in the browser next to the classical model.

    python experiments/m8_export_web.py
"""
from __future__ import annotations

import json

import numpy as np

from morphogen.baselines import GS_PRESETS, WolpertParams, wolpert_thresholds
from morphogen.runs import load_run
from morphogen.utils import RESULTS, ROOT, load_json


def best_seed(target):
    m5 = RESULTS / "m5_compare" / "results.json"
    if m5.exists():
        r = load_json(m5)
        if target in r and r[target].get("best_seed") is not None:
            return int(r[target]["best_seed"])
    best, bs = -1, None
    for p in (RESULTS / "runs" / target).glob("seed*"):
        if (p / "summary.json").exists():
            f = load_json(p / "summary.json")["test_fitness_mean"]
            if f > best:
                best, bs = f, int(p.name[4:])
    return bs


def export():
    rules = {}
    for t in ("spots", "stripes", "labyrinth", "flag"):
        sd = best_seed(t)
        if sd is None:
            continue
        cfg, nca, task, theta = load_run(RESULTS / "runs" / t / f"seed{sd}", "cpu")
        w = nca.unpack(theta)
        c = nca.cfg
        rules[t] = {
            "seed": sd, "C": c.channels, "Hd": c.hidden, "fire": c.fire_rate,
            "padding": c.padding, "source": c.source_channel, "visible": c.visible,
            "noise": c.init_noise, "bound": c.bound,
            "H": 32 if t == "flag" else 96, "W": 64 if t == "flag" else 96,
            "W1": np.round(w["W1"][0].numpy(), 5).flatten().tolist(),
            "b1": np.round(w["b1"][0].numpy(), 5).tolist(),
            "W2": np.round(w["W2"][0].numpy(), 5).flatten().tolist(),
            "fitness": load_json(RESULTS / "runs" / t / f"seed{sd}" / "summary.json")["test_fitness_mean"],
        }
    gs = {k: {"F": p.F, "k": p.k, "Du": p.Du, "Dv": p.Dv, "ax_u": p.ax_u, "ax_v": p.ax_v}
          for k, p in GS_PRESETS.items()}
    wp = WolpertParams()
    hi, lo = wolpert_thresholds(64, wp)
    wol = {"D": wp.D, "decay": wp.decay, "hi": hi, "lo": lo}
    html = TEMPLATE.replace("/*DATA*/", "const RULES = " + json.dumps(rules) + ";\nconst GS = "
                            + json.dumps(gs) + ";\nconst WOLPERT = " + json.dumps(wol) + ";")
    out = ROOT / "demo" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB) with rules: "
          + ", ".join(f"{t} seed {r['seed']}" for t, r in rules.items()))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MORPHOGEN: evolved pattern rules vs reaction-diffusion</title>
<style>
  :root, [data-theme=light] { --bg:#f6f4ef; --ink:#1d1b18; --muted:#6b665d; --line:#d9d4c9;
          --accent:#9c3d1c; --panel:#ffffff; color-scheme:light; }
  [data-theme=dark] { --bg:#15140f; --ink:#ece8df; --muted:#a8a296; --line:#3a362f;
          --accent:#e0794d; --panel:#211f1a; color-scheme:dark; }
  .toolbar { position:fixed; top:12px; right:14px; display:flex; gap:6px; z-index:10; }
  .toolbar button { font:13px/1 system-ui,sans-serif; padding:7px 11px; border-radius:6px;
                    border:1px solid var(--line); background:var(--panel); color:var(--ink);
                    cursor:pointer; }
  .toolbar button:hover { border-color:var(--ink); }
  .toolbar button:focus-visible, .tabs button:focus-visible, .row button:focus-visible {
                    outline:2px solid var(--accent); outline-offset:2px; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:15px/1.5 "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif; }
  main { max-width:1040px; margin:0 auto; padding:32px 20px 48px; }
  h1 { font-size:28px; margin:0 0 4px; letter-spacing:.01em; }
  .lede { color:var(--muted); margin:0 0 24px; max-width:720px; }
  .tabs { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:16px; }
  .tabs button { font:inherit; border:1px solid var(--line); background:var(--panel); color:var(--ink);
                 padding:6px 14px; border-radius:999px; cursor:pointer; }
  .tabs button[aria-pressed=true] { background:var(--ink); color:var(--bg); border-color:var(--ink); }
  .panels { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
  figure { margin:0; }
  canvas { width:100%; image-rendering:pixelated; background:#000; border-radius:4px;
           cursor:crosshair; display:block; }
  figcaption { font-size:13px; color:var(--muted); margin-top:6px; }
  figcaption b { color:var(--ink); font-weight:600; }
  .controls { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px 24px;
              margin:22px 0 10px; padding:16px 0; border-top:1px solid var(--line);
              border-bottom:1px solid var(--line); }
  label { display:flex; flex-direction:column; font-size:13px; color:var(--muted); gap:4px; }
  label span.v { color:var(--ink); font-variant-numeric:tabular-nums; }
  input[type=range] { accent-color:var(--accent); width:100%; }
  .row { display:flex; gap:8px; flex-wrap:wrap; }
  .row button { font:inherit; font-size:14px; padding:6px 12px; border:1px solid var(--ink);
                background:transparent; color:var(--ink); border-radius:4px; cursor:pointer; }
  .row button:hover { background:var(--ink); color:var(--bg); }
  .note { font-size:13px; color:var(--muted); max-width:760px; }
  @media (max-width:700px) { .panels { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="toolbar">
  <button id="langBtn" type="button"></button>
  <button id="themeBtn" type="button"></button>
</div>
<main>
  <h1>MORPHOGEN</h1>
  <p class="lede" data-i18n="lede"></p>
  <div class="tabs" id="tabs"></div>
  <div class="panels">
    <figure><canvas id="nca"></canvas><figcaption id="capN"></figcaption></figure>
    <figure><canvas id="ref"></canvas><figcaption id="capR"></figcaption></figure>
  </div>
  <div class="controls">
    <label><span data-i18n="speed"></span> <span class="v" id="spV"></span>
      <input type="range" id="speed" min="1" max="8" value="2"></label>
    <label><span data-i18n="noise"></span> <span class="v" id="nzV"></span>
      <input type="range" id="noise" min="0" max="100" value="0"></label>
    <label><span data-i18n="brush"></span> <span class="v" id="brV"></span>
      <input type="range" id="brush" min="2" max="30" value="10"></label>
    <label><span data-i18n="fire"></span> <span class="v" id="frV"></span>
      <input type="range" id="fire" min="10" max="100" value="50"></label>
    <div class="row" style="align-self:end">
      <button id="play"></button><button id="reset" data-i18n="reset"></button>
      <button id="cut" data-i18n="cut"></button>
    </div>
  </div>
  <p class="note" data-i18n="note"></p>
</main>
<script>
/*DATA*/
// ---------------------------------------------------------------- language + theme
const I18N = {
  en: { title: "MORPHOGEN: evolved pattern rules vs reaction-diffusion",
    lede: "Left: a local update rule <em>discovered</em> by neuroevolution (CMA-ES) from pattern statistics alone. Right: the classical model (Gray-Scott reaction-diffusion, or Wolpert's positional gradient for the flag). Click or drag on either canvas to erase tissue and watch it regrow.",
    speed: "Speed (steps per frame)", noise: "Noise added every step", brush: "Brush radius (damage)",
    fire: "NCA fire rate (fraction of cells updated per step)",
    play: "Play", pause: "Pause", reset: "New random start", cut: "Erase centre",
    note: "The NCA runs exactly the evolved parameters (8 channels, 3×3 perception through identity / Sobel / Laplacian filters, a 16-unit MLP, stochastic updates). The classical model runs many explicit Euler steps per NCA step so both form patterns in a similar time. Noise is scaled to each model's state range. Numbers and methods: see the README.",
    targets: { spots: "spots", stripes: "stripes", labyrinth: "labyrinth", flag: "flag" },
    evolved: "Evolved NCA", seed: "seed", params: "parameters", fitness: "test fitness",
    wolpert: "Wolpert gradient + 2 thresholds", aniso: "anisotropic diffusion",
    langBtn: "FR", langLabel: "Passer en français", themeDark: "Dark", themeLight: "Light",
    themeLabel: t => t === "dark" ? "Switch to light theme" : "Switch to dark theme" },
  fr: { title: "MORPHOGEN : règles de motifs évoluées vs réaction-diffusion",
    lede: "À gauche : une règle de mise à jour locale <em>découverte</em> par neuroévolution (CMA-ES) à partir des seules statistiques du motif. À droite : le modèle classique (réaction-diffusion de Gray-Scott, ou gradient positionnel de Wolpert pour le drapeau). Cliquez ou faites glisser sur l'un des deux canevas pour effacer du tissu et le regarder repousser.",
    speed: "Vitesse (pas par image)", noise: "Bruit ajouté à chaque pas", brush: "Rayon du pinceau (dégâts)",
    fire: "Taux de mise à jour de l'ACN (fraction des cellules mises à jour par pas)",
    play: "Lecture", pause: "Pause", reset: "Nouveau départ aléatoire", cut: "Effacer le centre",
    note: "L'ACN (automate cellulaire neuronal) exécute exactement les paramètres évolués : 8 canaux, perception 3×3 par filtres identité / Sobel / laplacien, un MLP de 16 unités, mises à jour stochastiques. Le modèle classique exécute plusieurs pas d'Euler explicites par pas de l'ACN, pour que les deux forment leur motif en un temps comparable. Le bruit est adapté à l'échelle de chaque modèle. Chiffres et méthodes : voir le README.",
    targets: { spots: "taches", stripes: "rayures", labyrinth: "labyrinthe", flag: "drapeau" },
    evolved: "ACN évolué", seed: "graine", params: "paramètres", fitness: "fitness de test",
    wolpert: "Gradient de Wolpert + 2 seuils", aniso: "diffusion anisotrope",
    langBtn: "EN", langLabel: "Switch to English", themeDark: "Sombre", themeLight: "Clair",
    themeLabel: t => t === "dark" ? "Passer au thème clair" : "Passer au thème sombre" },
};
function stored(key, allowed, fallback){
  try { const v = localStorage.getItem(key); return allowed.includes(v) ? v : fallback; }
  catch (e) { return fallback; } }
function store(key, v){ try { localStorage.setItem(key, v); } catch (e) {} }
let lang = stored("morphogen.lang", ["en", "fr"], "en");
let theme = stored("morphogen.theme", ["dark", "light"], "dark");
const T = () => I18N[lang];
const LAP = [0.25,0.5,0.25, 0.5,-3,0.5, 0.25,0.5,0.25];
const SX = [-1,0,1,-2,0,2,-1,0,1].map(v=>v/8), SY = [-1,-2,-1,0,0,0,1,2,1].map(v=>v/8);
let target = Object.keys(RULES)[0], running = true;
const $ = id => document.getElementById(id);
function gauss(){ let u=0,v=0; while(!u)u=Math.random(); while(!v)v=Math.random();
  return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v); }

// ---------------------------------------------------------------- NCA
class NCA {
  constructor(r){ Object.assign(this, r); this.N=this.H*this.W;
    this.s=new Float32Array(this.C*this.N); this.t=new Float32Array(this.C*this.N);
    this.p=new Float32Array(4*this.C); this.h=new Float32Array(this.Hd); this.reset(); }
  reset(){ for(let i=0;i<this.s.length;i++) this.s[i]=this.noise*gauss(); this.src(); }
  src(){ if(this.source===null) return; const o=this.source*this.N;
    for(let y=0;y<this.H;y++) for(let x=0;x<this.W;x++) this.s[o+y*this.W+x]=(x===0)?1:0; }
  get(c,y,x){ const H=this.H,W=this.W; y=(y+H)%H;
    if(this.padding==='circular') x=(x+W)%W; else if(x<0||x>=W) return 0;
    return this.s[c*this.N+y*W+x]; }
  step(fire, noise){
    const {C,Hd,W,H,N,W1,b1,W2,s,t,p,h}=this; t.set(s);
    for(let y=0;y<H;y++) for(let x=0;x<W;x++){
      if(Math.random()>=fire) continue;
      for(let c=0;c<C;c++){ let a=0,gx=0,gy=0,l=0,k=0;
        for(let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++,k++){
          const v=this.get(c,y+dy,x+dx); gx+=SX[k]*v; gy+=SY[k]*v; l+=LAP[k]*v; }
        a=s[c*N+y*W+x]; p[4*c]=a; p[4*c+1]=gx; p[4*c+2]=gy; p[4*c+3]=l; }
      for(let j=0;j<Hd;j++){ let z=b1[j]; for(let f=0;f<4*C;f++) z+=p[f]*W1[f*Hd+j]; h[j]=Math.tanh(z); }
      for(let c=0;c<C;c++){ let d=0; for(let j=0;j<Hd;j++) d+=h[j]*W2[j*C+c];
        let v=s[c*N+y*W+x]+d; v=Math.max(-this.bound,Math.min(this.bound,v)); t[c*N+y*W+x]=v; } }
    if(noise>0) for(let i=0;i<t.length;i++) t[i]+=noise*gauss();
    this.s.set(t); this.src(); }
  erase(cx,cy,r){ for(let c=0;c<this.C;c++) for(let y=0;y<this.H;y++) for(let x=0;x<this.W;x++)
      if((x-cx)**2+(y-cy)**2<=r*r) this.s[c*this.N+y*this.W+x]=0; this.src(); }
  draw(img){ const d=img.data, N=this.N;
    if(this.visible.length===3){ const cols=[[33,69,158],[242,242,242],[204,33,43]];
      for(let i=0;i<N;i++){ let b=0,bv=-1e9; for(let k=0;k<3;k++){const v=this.s[this.visible[k]*N+i]; if(v>bv){bv=v;b=k;}}
        d[4*i]=cols[b][0]; d[4*i+1]=cols[b][1]; d[4*i+2]=cols[b][2]; d[4*i+3]=255; } }
    else for(let i=0;i<N;i++) magma(Math.min(1,Math.max(0,this.s[this.visible[0]*N+i])), d, 4*i); }
}
// ---------------------------------------------------------------- Gray-Scott
class GrayScott {
  constructor(p,H,W){ Object.assign(this,p); this.H=H; this.W=W; this.N=H*W;
    this.u=new Float32Array(this.N); this.v=new Float32Array(this.N);
    this.u2=new Float32Array(this.N); this.v2=new Float32Array(this.N); this.reset(); }
  reset(){ const {H,W}=this; this.u.fill(1); this.v.fill(0);
    for(let i=0;i<this.N;i++) if(Math.random()<0.08/9){ const cy=(i/W)|0, cx=i%W;
      for(let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++){ const j=((cy+dy+H)%H)*W+(cx+dx+W)%W; this.u[j]=0.5; this.v[j]=0.25; } }
    for(let i=0;i<this.N;i++){ this.u[i]=Math.min(1,Math.max(0,this.u[i]+0.02*gauss())); this.v[i]=Math.min(1,Math.max(0,this.v[i]+0.02*gauss())); } }
  step(n, noise){ const {H,W,u,v,u2,v2,F,k,Du,Dv,ax_u,ax_v}=this;
    for(let it=0;it<n;it++){
      for(let y=0;y<H;y++){ const ym=((y-1+H)%H)*W, yp=((y+1)%H)*W, yc=y*W;
        for(let x=0;x<W;x++){ const xm=(x-1+W)%W, xp=(x+1)%W, i=yc+x;
          const lu=ax_u*(u[yc+xm]+u[yc+xp]-2*u[i])+(u[ym+x]+u[yp+x]-2*u[i]);
          const lv=ax_v*(v[yc+xm]+v[yc+xp]-2*v[i])+(v[ym+x]+v[yp+x]-2*v[i]);
          const uvv=u[i]*v[i]*v[i];
          u2[i]=u[i]+Du*lu-uvv+F*(1-u[i]); v2[i]=v[i]+Dv*lv+uvv-(F+k)*v[i]; } }
      if(noise>0) for(let i=0;i<this.N;i++){ u2[i]+=noise*0.3*gauss()/Math.sqrt(n); v2[i]+=noise*0.1*gauss()/Math.sqrt(n); }
      u.set(u2); v.set(v2); } }
  erase(cx,cy,r){ for(let y=0;y<this.H;y++) for(let x=0;x<this.W;x++)
      if((x-cx)**2+(y-cy)**2<=r*r){ const i=y*this.W+x; this.u[i]=1; this.v[i]=0; } }
  draw(img){ for(let i=0;i<this.N;i++) magma(Math.min(1,Math.max(0,this.v[i]/0.35)), img.data, 4*i); }
}
// ---------------------------------------------------------------- Wolpert
class Wolpert {
  constructor(p,H,W){ Object.assign(this,p); this.H=H; this.W=W; this.N=H*W;
    this.m=new Float32Array(this.N); this.m2=new Float32Array(this.N); this.reset(); }
  reset(){ this.m.fill(0); this.src(); }
  src(){ for(let y=0;y<this.H;y++) this.m[y*this.W]=1; }
  step(n, noise){ const {H,W,m,m2,D,decay}=this;
    for(let it=0;it<n;it++){
      for(let y=0;y<H;y++) for(let x=0;x<W;x++){ const i=y*W+x;
        const l=m[y*W+Math.max(0,x-1)]+m[y*W+Math.min(W-1,x+1)]+m[Math.max(0,y-1)*W+x]+m[Math.min(H-1,y+1)*W+x]-4*m[i];
        m2[i]=m[i]+D*l-decay*m[i]+(noise>0?noise*0.05*gauss()/Math.sqrt(n):0); }
      m.set(m2); this.src(); } }
  erase(cx,cy,r){ for(let y=0;y<this.H;y++) for(let x=0;x<this.W;x++)
      if((x-cx)**2+(y-cy)**2<=r*r) this.m[y*this.W+x]=0; this.src(); }
  draw(img){ const cols=[[33,69,158],[242,242,242],[204,33,43]], d=img.data;
    for(let i=0;i<this.N;i++){ const v=this.m[i], b=v>=this.hi?0:(v<this.lo?2:1);
      d[4*i]=cols[b][0]; d[4*i+1]=cols[b][1]; d[4*i+2]=cols[b][2]; d[4*i+3]=255; } }
}
// magma colormap (5-stop approximation)
const MAG=[[0,0,4],[81,18,124],[183,55,121],[252,137,97],[252,253,191]];
function magma(t,d,o){ const x=t*4, i=Math.min(3,Math.floor(x)), f=x-i, a=MAG[i], b=MAG[i+1];
  d[o]=a[0]+(b[0]-a[0])*f; d[o+1]=a[1]+(b[1]-a[1])*f; d[o+2]=a[2]+(b[2]-a[2])*f; d[o+3]=255; }

// ---------------------------------------------------------------- app
let A, B, imgA, imgB; const cA=$('nca'), cB=$('ref'), xA=cA.getContext('2d'), xB=cB.getContext('2d');
const REF_STEPS = 24;  // classical Euler steps per NCA step
function setup(t){ target=t; const r=RULES[t];
  A=new NCA(r); B = t==='flag' ? new Wolpert(WOLPERT, r.H, r.W) : new GrayScott(GS[t], r.H, r.W);
  for(const c of [cA,cB]){ c.width=r.W; c.height=r.H; }
  imgA=xA.createImageData(r.W,r.H); imgB=xB.createImageData(r.W,r.H);
  captions();
  document.querySelectorAll('#tabs button').forEach(b=>b.setAttribute('aria-pressed', b.dataset.t===t)); }
function fx(v){ return lang==='fr' ? String(v).replace('.', ',') : String(v); }
function captions(){ const t=target, r=RULES[t], L=T();
  $('capN').innerHTML=`<b>${L.evolved}</b> (${L.targets[t]}, ${L.seed} ${r.seed}, 656 ${L.params}, ${L.fitness} ${fx(r.fitness.toFixed(2))})`;
  $('capR').innerHTML= t==='flag' ? `<b>${L.wolpert}</b> (4 ${L.params})`
    : `<b>Gray-Scott</b> F=${fx(GS[t].F)}, k=${fx(GS[t].k)}${GS[t].ax_u!==1?', '+L.aniso:''} (${GS[t].ax_u!==1?5:4} ${L.params})`; }
for(const t of Object.keys(RULES)){ const b=document.createElement('button'); b.dataset.t=t;
  b.onclick=()=>setup(t); $('tabs').appendChild(b); }
function applyLang(){ const L=T(); document.documentElement.lang=lang; document.title=L.title;
  document.querySelectorAll('[data-i18n]').forEach(el=>{ el.innerHTML=L[el.dataset.i18n]; });
  document.querySelectorAll('#tabs button').forEach(b=>{ b.textContent=L.targets[b.dataset.t]||b.dataset.t; });
  $('play').textContent = running ? L.pause : L.play;
  $('langBtn').textContent=L.langBtn; $('langBtn').setAttribute('aria-label', L.langLabel); $('langBtn').title=L.langLabel;
  applyTheme(); if(A) captions(); labels(); }
function applyTheme(){ const L=T(); document.documentElement.dataset.theme=theme;
  $('themeBtn').textContent = theme==='dark' ? L.themeLight : L.themeDark;
  $('themeBtn').setAttribute('aria-label', L.themeLabel(theme)); $('themeBtn').title=L.themeLabel(theme); }
$('langBtn').onclick=()=>{ lang = lang==='en' ? 'fr' : 'en'; store('morphogen.lang', lang); applyLang(); };
$('themeBtn').onclick=()=>{ theme = theme==='dark' ? 'light' : 'dark'; store('morphogen.theme', theme); applyTheme(); };
function brush(canvas, model, e){ const r=canvas.getBoundingClientRect();
  const x=(e.clientX-r.left)/r.width*canvas.width, y=(e.clientY-r.top)/r.height*canvas.height;
  model.erase(x,y,+$('brush').value * canvas.width/96); }
for(const [c,get] of [[cA,()=>A],[cB,()=>B]]){ let down=false;
  c.addEventListener('pointerdown',e=>{down=true; brush(c,get(),e);});
  c.addEventListener('pointermove',e=>{ if(down) brush(c,get(),e); });
  window.addEventListener('pointerup',()=>down=false); }
$('play').onclick=()=>{ running=!running; $('play').textContent=running?T().pause:T().play; };
$('reset').onclick=()=>{ A.reset(); B.reset(); };
$('cut').onclick=()=>{ const r=RULES[target];
  if(target==='flag'){ for(const m of [A,B]) for(let x=r.W/3;x<2*r.W/3;x+=2) for(let y=0;y<r.H;y+=2) m.erase(x,y,2); }
  else { A.erase(r.W/2,r.H/2,r.W/4); B.erase(r.W/2,r.H/2,r.W/4); } };
function labels(){ $('spV').textContent=$('speed').value; $('nzV').textContent=fx(($('noise').value/1000).toFixed(3));
  $('brV').textContent=$('brush').value; $('frV').textContent=fx(($('fire').value/100).toFixed(2)); }
document.querySelectorAll('input').forEach(i=>i.oninput=labels); labels();
function frame(){ if(running){ const n=+$('speed').value, nz=$('noise').value/1000, fr=$('fire').value/100;
    for(let i=0;i<n;i++){ A.step(fr, nz); B.step(REF_STEPS, nz); } }
  A.draw(imgA); xA.putImageData(imgA,0,0); B.draw(imgB); xB.putImageData(imgB,0,0);
  requestAnimationFrame(frame); }
applyLang(); setup(target); frame();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    export()
