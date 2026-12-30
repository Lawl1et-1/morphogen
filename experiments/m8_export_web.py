"""Export the best evolved rule of each target into a single self-contained HTML page
(demo/index.html) that runs the NCA in the browser next to the classical model.

    python experiments/m8_export_web.py
"""
from __future__ import annotations

import base64
import json

import numpy as np

from morphogen.baselines import GS_PRESETS, WolpertParams, wolpert_thresholds
from morphogen.regularity import null_patterns
from morphogen.runs import load_run
from morphogen.utils import RESULTS, ROOT, load_json


NEW = "_b600"  # suffix of the rules evolved with the larger budget (experiments/m9_budget.py)
TARGETS = ("spots", "stripes", "labyrinth", "flag")


def new_suffix(target):
    return "_v3" if target == "flag" else NEW


def best_seed(target, suffix=""):
    """The rule shown in the demo: best M5 score of its run (the table gives all seeds)."""
    m5 = RESULTS / ("m5_compare_flag_v3" if target == "flag" and suffix else
                    f"m5_compare{suffix}") / "results.json"
    if m5.exists():
        r = load_json(m5)
        if target in r and r[target].get("best_seed") is not None:
            return int(r[target]["best_seed"])
    best, bs = -1, None
    for p in (RESULTS / "runs" / (target + suffix)).glob("seed*"):
        if (p / "summary.json").exists():
            f = load_json(p / "summary.json")["test_fitness_mean"]
            if f > best:
                best, bs = f, int(p.name[4:])
    return bs


def ms(vals):
    return f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}"


def summary():
    """Key-results table: everything is read from results/ (2 decimals, as in the README)."""
    ba = load_json(RESULTS / "m9_before_after" / "results.json")
    fair = load_json(RESULTS / "m9_fair_baseline" / "results.json")["own_target"]
    m5 = load_json(RESULTS / "m5_compare" / "results.json")
    out = {}
    for t in TARGETS:
        row = {"p_nca": int(next(iter(m5[t]["nca"].values()))["n_params"]),
               "p_base": int(m5[t]["classical"]["n_params"])}
        for key, run in (("v1", t), ("new", t + new_suffix(t))):
            if run not in ba.get(t, {}):
                continue
            rs = list(ba[t][run]["seeds"].values())
            ok = [r["frac_flag"] >= 0.5 if t == "flag" else r["kind"] == t for r in rs]
            row[key] = {"ok": int(sum(ok)), "n": len(rs), "fit2": ms([r["fitness_v2"] for r in rs]),
                        "fit3": ms([r["fitness_v3"] for r in rs]),
                        "s2": ms([r["score_v2"] for r in rs]), "s3": ms([r["score_v3"] for r in rs])}
        if t == "flag":
            row["smooth"] = [f"{m5[t]['classical']['stats_L64']['score']:.2f}"] * 2
        else:
            row["smooth"] = [f"{fair[t][f'smooth_v{v}']['mean']:.2f}" for v in (2, 3)]
            row["bin"] = [f"{fair[t][f'binarised_v{v}']['mean']:.2f}" for v in (2, 3)]
        out[t] = row
    return out


def rule_data(target, run, seed, score):
    cfg, nca, task, theta = load_run(RESULTS / "runs" / run / f"seed{seed}", "cpu")
    w = nca.unpack(theta)
    c = nca.cfg
    flag = target == "flag"
    return {
        "seed": seed, "C": c.channels, "Hd": c.hidden, "fire": c.fire_rate,
        "padding": c.padding, "source": c.source_channel, "visible": c.visible,
        "noise": c.init_noise, "bound": c.bound, "H": 32 if flag else 96, "W": 64 if flag else 96,
        "W1": np.round(w["W1"][0].numpy(), 5).flatten().tolist(),
        "b1": np.round(w["b1"][0].numpy(), 5).tolist(),
        "W2": np.round(w["W2"][0].numpy(), 5).flatten().tolist(),
        "score": round(score, 3),
    }


def static_noise(n=4, L=96):
    """Filtered-noise images that never change (the static control of m11_static.py): four images per
    target, packed to one bit per cell, with the snapshot score (v2, 64 x 64) of the same recipe."""
    null = load_json(RESULTS / "m11_static" / "results.json")["null"]["64"]
    out = {}
    for t, d in null.items():
        bw, fill = map(float, d["best"].split("/"))
        x = null_patterns(n, L, bw, fill, angle_sd=0.25 if t == "stripes" else None, seed=3).numpy() > 0.5
        out[t] = {"score": round(d["best_fresh"]["v2"], 2),
                  "img": [base64.b64encode(np.packbits(i.flatten()).tobytes()).decode() for i in x]}
    return out


def export():
    ba = load_json(RESULTS / "m9_before_after" / "results.json")
    rules = {}
    for t in TARGETS:
        rules[t] = {}
        for key, suffix in (("v1", ""), ("new", new_suffix(t))):
            sd, run = best_seed(t, suffix), t + suffix
            if sd is not None and run in ba.get(t, {}):
                rules[t][key] = rule_data(t, run, sd, ba[t][run]["seeds"][str(sd)]["score_v2"])
        # same network trained by gradient descent: best rule of the two backprop runs
        sc = {(run, int(k)): r["score_v2"] for run in (f"backprop_{t}", f"backprop_{t}_recover")
              for k, r in ba.get(t, {}).get(run, {"seeds": {}})["seeds"].items()}
        if sc:
            run, sd = max(sc, key=sc.get)
            rules[t]["bp"] = rule_data(t, run, sd, sc[run, sd])
    gs = {k: {"F": p.F, "k": p.k, "Du": p.Du, "Dv": p.Dv, "ax_u": p.ax_u, "ax_v": p.ax_v}
          for k, p in GS_PRESETS.items()}
    wp = WolpertParams()
    hi, lo = wolpert_thresholds(64, wp)
    wol = {"D": wp.D, "decay": wp.decay, "hi": hi, "lo": lo}
    html = TEMPLATE.replace("/*DATA*/", "const RULES = " + json.dumps(rules) + ";\nconst GS = "
                            + json.dumps(gs) + ";\nconst STATIC = " + json.dumps(static_noise()) + ";\nconst WOLPERT = " + json.dumps(wol) + ";\nconst SUMMARY = "
                            + json.dumps(summary(), ensure_ascii=False) + ";")
    out = ROOT / "demo" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB) with rules: "
          + ", ".join(f"{t} " + "/".join(f"{k} seed {r['seed']}" for k, r in v.items())
                      for t, v in rules.items()))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MORPHOGEN: evolved pattern rules vs reaction-diffusion</title>
<script>
  // apply a theme the visitor chose before (v2 keys: earlier test values are ignored);
  // otherwise light, whatever the OS colour scheme
  try { var t0 = localStorage.getItem("morphogen.v2.theme");
        document.documentElement.dataset.theme = (t0 === "dark" || t0 === "light") ? t0 : "light"; }
  catch (e) { document.documentElement.dataset.theme = "light"; }
</script>
<style>
  :root, [data-theme=light] { --bg:#f6f4ef; --ink:#1d1b18; --muted:#6b665d; --line:#d9d4c9;
          --accent:#9c3d1c; --panel:#ffffff; color-scheme:light; }
  [data-theme=dark] { --bg:#15140f; --ink:#ece8df; --muted:#a8a296; --line:#3a362f;
          --accent:#e0794d; --panel:#211f1a; color-scheme:dark; }
  .toolbar { position:fixed; top:12px; right:14px; display:flex; gap:8px; z-index:10; }
  .seg { display:inline-flex; border:1px solid var(--line); border-radius:3px; overflow:hidden;
         background:var(--panel); }
  .seg button { font:13px/1 system-ui,sans-serif; padding:8px 11px; border:0; margin:0;
                background:transparent; color:var(--muted); cursor:pointer; min-height:32px; }
  .seg button + button { border-left:1px solid var(--line); }
  .seg button:hover { color:var(--ink); }
  .seg button[aria-pressed=true] { background:var(--ink); color:var(--bg); font-weight:600; }
  .seg button:focus-visible, .tabs button:focus-visible, .row button:focus-visible, a:focus-visible {
                    outline:2px solid var(--accent); outline-offset:2px; }
  figcaption.top { margin:0 0 6px; }
  .view { display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px; margin-top:8px; font-size:13px; color:var(--muted); }
  .view[hidden] { display:none; }
  .view .seg button { padding:6px 10px; min-height:28px; }
  td small { color:var(--muted); font-size:12px; }
  section.info { margin-top:34px; }
  section.info ul, section.info p { max-width:860px; }
  section.info h2 { font-size:20px; margin:0 0 10px; }
  section.info h3 { font-size:15px; margin:18px 0 6px; }
  section.info ul { margin:0; padding-left:20px; }
  section.info li { margin:3px 0; }
  .table-wrap { overflow-x:auto; -webkit-overflow-scrolling:touch; border:1px solid var(--line);
                border-radius:6px; background:var(--panel); }
  table { border-collapse:collapse; width:100%; min-width:840px; font-size:14px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
  th { font-weight:600; color:var(--muted); font-size:13px; }
  tr:last-child td, tr:last-child th { border-bottom:0; }
  tbody th[scope=row] { position:sticky; left:0; background:var(--panel); color:var(--ink); }
  td.num { font-variant-numeric:tabular-nums; white-space:nowrap; }
  .fine { font-size:13px; color:var(--muted); margin:8px 0 0; }
  a { color:var(--accent); }
  .more { margin-top:22px; font-size:15px; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:15px/1.5 "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif; }
  main { max-width:1040px; margin:0 auto; padding:32px 20px 48px; }
  h1 { font-size:28px; margin:0 0 4px; letter-spacing:.01em; }
  .lede { color:var(--muted); margin:0 0 24px; max-width:720px; }
  .tabs { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:16px; }
  .tabs button { font:inherit; border:1px solid var(--line); background:var(--panel); color:var(--ink);
                 padding:6px 14px; border-radius:3px; cursor:pointer; }
  .tabs button[aria-pressed=true] { background:var(--ink); color:var(--bg); border-color:var(--ink); }
  .panels { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
  figure { margin:0; }
  canvas { width:100%; image-rendering:pixelated; background:#000; border-radius:4px; touch-action:none;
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
                background:transparent; color:var(--ink); border-radius:3px; cursor:pointer; }
  .row button:hover { background:var(--ink); color:var(--bg); }
  .row button:disabled { opacity:.5; cursor:default; }
  .clock { font-size:13px; color:var(--muted); margin:0; font-variant-numeric:tabular-nums; }
  .note { font-size:13px; color:var(--muted); max-width:760px; }
  @media (max-width:700px) {
    .panels { grid-template-columns:1fr; }
    .toolbar { position:absolute; top:10px; right:10px; }
    main { padding-top:58px; }
    h1 { font-size:24px; }
  }
</style>
</head>
<body>
<div class="toolbar">
  <div class="seg" role="group" id="langSeg">
    <button type="button" data-lang="en" lang="en">EN</button><button type="button" data-lang="fr" lang="fr">FR</button>
  </div>
  <div class="seg" role="group" id="themeSeg">
    <button type="button" data-theme-choice="light"></button><button type="button" data-theme-choice="dark"></button>
  </div>
</div>
<main>
  <h1>MORPHOGEN</h1>
  <p class="lede" data-i18n="lede"></p>
  <div class="tabs" id="tabs"></div>
  <div class="panels">
    <figure><figcaption class="top" id="capN"></figcaption><canvas id="nca"></canvas>
      <div class="view" id="ruleView"><span data-i18n="ruleL"></span>
        <div class="seg" role="group" id="ruleSeg">
          <button type="button" data-rule="v1"></button><button type="button" data-rule="new"></button><button type="button" data-rule="bp"></button></div></div></figure>
    <figure><figcaption class="top" id="capR"></figcaption><canvas id="ref"></canvas>
      <div class="view" id="pigView"><span data-i18n="pigL"></span>
        <div class="seg" role="group" id="pigSeg">
          <button type="button" data-pig="smooth"></button><button type="button" data-pig="bin"></button><button type="button" data-pig="static"></button></div></div></figure>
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
      <button id="cut" data-i18n="cut"></button><button id="jump"></button>
    </div>
    <p class="clock" id="clock" style="align-self:center"></p>
  </div>
  <p class="note" data-i18n="note"></p>

  <section class="info" id="method">
    <h2 data-i18n="methodH"></h2>
    <ul data-i18n="methodL"></ul>
  </section>

  <section class="info" id="results">
    <h2 data-i18n="resultsH"></h2>
    <div class="table-wrap"><table>
      <thead><tr id="resHead"></tr></thead>
      <tbody id="resBody"></tbody>
    </table></div>
    <p class="fine" data-i18n="tableNote"></p>
    <h3 data-i18n="mechH"></h3>
    <ul data-i18n="mechL"></ul>
    <h3 data-i18n="outH"></h3>
    <ul data-i18n="outL"></ul>
    <h3 data-i18n="ablH"></h3>
    <ul data-i18n="ablL"></ul>
    <p class="more"><a href="https://github.com/Lawl1et-1/morphogen#readme" data-i18n="more"></a></p>
  </section>
</main>
<script>
/*DATA*/
// ---------------------------------------------------------------- language + theme
const I18N = {
  en: { title: "MORPHOGEN: evolved pattern rules vs reaction-diffusion",
    lede: "Left: a local update rule <em>discovered</em> by neuroevolution from pattern statistics alone. Right: the classical model (Gray-Scott reaction-diffusion, or Wolpert's positional gradient for the flag). Press and drag on either canvas to erase tissue; release to watch it regrow.",
    speed: "Speed (steps per frame)", noise: "Noise added every step", brush: "Brush radius (damage)",
    fire: "NCA fire rate (fraction of cells updated per step)",
    play: "Play", pause: "Pause", reset: "New random start", cut: "Erase centre", jump: "Jump to 16 T", stop: "Stop", clock: "Time", clockT: "T = 256 NCA steps, the time the rules were selected for",
    note: "The NCA runs exactly the evolved parameters (8 channels, 3×3 perception through identity / Sobel / Laplacian filters, a 16-unit MLP, stochastic updates). The classical model runs many explicit Euler steps per NCA step so both form patterns in a similar time. Noise is scaled to each model's state range.",
    targets: { spots: "spots", stripes: "stripes", labyrinth: "labyrinth", flag: "flag" },
    evolved: "Evolved NCA", seed: "seed", params: "parameters", score: "pattern score",
    ruleL: "Rule", rules: { v1: "first", new: "new", bp: "backprop (example that collapses)" }, trained: "Same network, trained by backprop", pigL: "Compare with", pigs: { smooth: "Gray-Scott", bin: "binarised", static: "static noise" }, staticCap: "a still image of filtered noise: no rule, no dynamics, never changes",
    wolpert: "Wolpert gradient + 2 thresholds", aniso: "anisotropic diffusion",
    langGroup: "Language", themeGroup: "Theme", light: "Light", dark: "Dark",
    methodH: "Method",
    methodL: "<li>A 2D grid of cells, each with an internal state vector (8 channels), that communicate only with their 3×3 neighbours.</li><li>One small neural update rule (656 parameters) shared by all cells, applied through a random update mask (half the cells per step).</li><li>The rules are found by neuroevolution, with no hand-designed rule and no backpropagation: CMA-ES with 12,800 rule evaluations (first rules), then OpenAI-ES with 38,400 (new patterns) and CMA-ES with 38,400 more (new flag). The “backprop” rule is the same network trained by gradient descent, for comparison.</li><li>The fitness uses pattern statistics only (Fourier spectrum around the target wavelength, morphology and connectivity via the Euler number, anisotropy, stability, survival; for the flag, positional information and band widths), never a pixel-by-pixel match.</li><li>Baselines: Gray-Scott reaction-diffusion (4 parameters, 5 for oriented stripes) and Wolpert's positional gradient for the flag (4 parameters).</li>",
    resultsH: "Key results",
    th: ["Target", "Seeds that succeed", "Test fitness: first → new", "Pattern score: first rules", "Pattern score: new rules", "Gray-Scott, smooth", "Gray-Scott, binarised", "Parameters: evolved / baseline"],
    flagOk: "three clean bands",
    tableNote: "Mean ± std over seeds. Large numbers use fitness v2, small ones v3 (v2 without its black-and-white term), so a gain under both is not just a change of metric. Test fitness: the training objective on 16 unseen initial conditions. Pattern score: the same snapshot statistics applied to both models after their own formation time (0 to 1). Evolved pigment is almost black and white, and sharp edges cost points, so Gray-Scott is shown as it is and thresholded at 0.5. The flag baseline is Wolpert's model.",
    mechH: "How the evolved rules work",
    mechL: "<li>The Laplacian is the main input: removing it destroys every pattern.</li><li>Diffusion plus reaction explains only 41–70 % of the update in the first pattern rules and 49–80 % in the new ones, against 96 % or more for Gray-Scott: the rules are not reaction-diffusion in the strict sense.</li><li>The symmetry is broken by the random update order: patterns form even from an exactly uniform start. The pattern size does not come from a Turing instability: where linear theory applies it predicts 1.4–2.6 px, against 10.6–13.5 px observed (2 of the 15 new rules meet Turing's formal criterion, at that same wrong scale).</li>",
    outH: "What improved, and what did not",
    outL: "<li><strong>Better:</strong> spots, stripes and labyrinths all improved under both fitness versions, and part of the first gap to Gray-Scott was the metric punishing sharp edges.</li><li><strong>Still behind:</strong> every target stays below thresholded Gray-Scott, and one spot rule and one labyrinth rule of five did not get past the first round.</li><li><strong>French flag, partly solved:</strong> 3 of 5 new rules form three clean bands (first rules: none), but only one, shown here, keeps them and regrows them after damage.</li><li><strong>Backpropagation:</strong> the same network trained by gradient descent reached a higher spot fitness once (0.64, best evolved rule 0.57), mostly thanks to smoother pigment. The rule shown is one example that collapses when left running, chosen from an earlier run. In the later study, 3 of 10 plain backprop rules kept their spots, and 4 of 5 did with a state pool or with 8 % weight noise. Four of the five new evolved spot rules keep theirs. <a href='https://github.com/Lawl1et-1/morphogen/blob/main/docs/final_report.md'>Final report</a></li>",
    ablH: "Ablations (first rules: spots, 5 seeds each, equal budget)",
    ablL: "<li>Synchronous updates: 0 of 5 seeds make spots; all five make stripes instead.</li><li>Population 64 × 200 generations (0.41 ± 0.02) beats 16 × 800 (0.29 ± 0.07) at the same budget.</li><li>OpenAI-ES (0.42 ± 0.10) is about level with CMA-ES (0.40 ± 0.04); both beat the GA (0.34 ± 0.02).</li>",
    more: "Full details, methods and reproducible code: README on GitHub" },
  fr: { title: "MORPHOGEN : règles de motifs évoluées vs réaction-diffusion",
    lede: "À gauche : une règle de mise à jour locale <em>découverte</em> par neuroévolution à partir des seules statistiques du motif. À droite : le modèle classique (réaction-diffusion de Gray-Scott, ou gradient positionnel de Wolpert pour le drapeau). Appuyez et faites glisser sur l'un des deux canevas pour effacer du tissu ; relâchez pour le regarder repousser.",
    speed: "Vitesse (pas par image)", noise: "Bruit ajouté à chaque pas", brush: "Rayon du pinceau (dégâts)",
    fire: "Taux de mise à jour de l'ACN (fraction des cellules mises à jour par pas)",
    play: "Lecture", pause: "Pause", reset: "Nouveau départ aléatoire", cut: "Effacer le centre", jump: "Aller à 16 T", stop: "Arrêter", clock: "Temps", clockT: "T = 256 pas de l'ACN, la durée sur laquelle les règles ont été sélectionnées",
    note: "L'ACN (automate cellulaire neuronal) exécute exactement les paramètres évolués : 8 canaux, perception 3×3 par filtres identité / Sobel / laplacien, un MLP de 16 unités, mises à jour stochastiques. Le modèle classique exécute plusieurs pas d'Euler explicites par pas de l'ACN, pour que les deux forment leur motif en un temps comparable. Le bruit est adapté à l'échelle de chaque modèle.",
    targets: { spots: "taches", stripes: "rayures", labyrinth: "labyrinthe", flag: "drapeau" },
    evolved: "ACN évolué", seed: "graine", params: "paramètres", score: "score du motif",
    ruleL: "Règle", rules: { v1: "première", new: "nouvelle", bp: "backprop (exemple qui s'effondre)" }, trained: "Même réseau, entraîné par rétropropagation", pigL: "Comparer à", pigs: { smooth: "Gray-Scott", bin: "binarisé", static: "bruit fixe" }, staticCap: "une image fixe de bruit filtré : ni règle ni dynamique, ne change jamais",
    wolpert: "Gradient de Wolpert + 2 seuils", aniso: "diffusion anisotrope",
    langGroup: "Langue", themeGroup: "Thème", light: "Clair", dark: "Sombre",
    methodH: "Méthode",
    methodL: "<li>Une grille 2D de cellules, chacune avec un vecteur d'état interne (8 canaux), qui ne communiquent qu'avec leurs 3×3 voisines.</li><li>Une seule petite règle de mise à jour neuronale (656 paramètres), partagée par toutes les cellules et appliquée à travers un masque aléatoire (la moitié des cellules à chaque pas).</li><li>Les règles sont trouvées par neuroévolution, sans règle écrite à la main ni rétropropagation : CMA-ES avec 12 800 évaluations de règles (premières règles), puis OpenAI-ES avec 38 400 (nouveaux motifs) et CMA-ES avec 38 400 de plus (nouveau drapeau). La règle « backprop » est le même réseau, entraîné par descente de gradient, pour comparaison.</li><li>La fitness n'utilise que des statistiques du motif (spectre de Fourier autour de la longueur d'onde cible, morphologie et connexité via le nombre d'Euler, anisotropie, stabilité, survie ; pour le drapeau, information positionnelle et largeur des bandes), jamais une comparaison pixel par pixel.</li><li>Références : réaction-diffusion de Gray-Scott (4 paramètres, 5 pour les rayures orientées) et gradient positionnel de Wolpert pour le drapeau (4 paramètres).</li>",
    resultsH: "Résultats principaux",
    th: ["Cible", "Graines réussies", "Fitness de test : premières → nouvelles", "Score du motif : premières règles", "Score du motif : nouvelles règles", "Gray-Scott, lisse", "Gray-Scott, binarisé", "Paramètres : évolué / référence"],
    flagOk: "trois bandes nettes",
    tableNote: "Moyenne ± écart-type sur les graines. Les grands chiffres utilisent la fitness v2, les petits la v3 (la v2 sans son terme noir et blanc) : un gain visible avec les deux n'est pas un simple changement de mesure. Fitness de test : l'objectif d'entraînement sur 16 conditions initiales jamais vues. Score du motif : les mêmes statistiques instantanées appliquées aux deux modèles après leur propre temps de formation (de 0 à 1). Le pigment évolué est presque noir et blanc, et les bords nets coûtent des points : Gray-Scott est donc montré tel quel et seuillé à 0,5. La référence du drapeau est le modèle de Wolpert.",
    mechH: "Comment fonctionnent les règles évoluées",
    mechL: "<li>Le laplacien est l'entrée principale : le supprimer détruit tous les motifs.</li><li>Diffusion plus réaction n'explique que 41 à 70 % de la mise à jour dans les premières règles de motifs et 49 à 80 % dans les nouvelles, contre 96 % ou plus pour Gray-Scott : ce n'est pas de la réaction-diffusion au sens strict.</li><li>La symétrie est brisée par l'ordre aléatoire des mises à jour : les motifs se forment même à partir d'un état exactement uniforme. La taille du motif ne vient pas d'une instabilité de Turing : là où la théorie linéaire s'applique, elle prédit 1,4 à 2,6 px, contre 10,6 à 13,5 px observés (2 des 15 nouvelles règles remplissent le critère formel de Turing, à cette même mauvaise échelle).</li>",
    outH: "Ce qui a progressé, et ce qui n'a pas progressé",
    outL: "<li><strong>Mieux :</strong> taches, rayures et labyrinthes progressent tous avec les deux versions de la fitness, et une partie de l'écart initial avec Gray-Scott venait de la mesure, qui pénalise les bords nets.</li><li><strong>Toujours derrière :</strong> chaque motif reste sous Gray-Scott seuillé, et une règle sur cinq pour les taches comme pour les labyrinthes n'a pas dépassé le premier essai.</li><li><strong>Drapeau français, résolu en partie :</strong> 3 nouvelles règles sur 5 forment trois bandes nettes (aucune au premier essai), mais une seule, montrée ici, les conserve et les reforme après un dommage.</li><li><strong>Rétropropagation :</strong> le même réseau entraîné par descente de gradient a atteint une fois une fitness plus haute sur les taches (0,64, contre 0,57 pour la meilleure règle évoluée), surtout grâce à un pigment plus lisse. La règle montrée est un exemple qui s'effondre quand on la laisse tourner, choisi dans une série antérieure. Dans l'étude ultérieure, 3 règles sur 10 entraînées par simple rétropropagation ont conservé leurs taches, et 4 sur 5 avec une réserve d'états ou avec 8 % de bruit sur les poids. Quatre des cinq nouvelles règles évoluées pour les taches conservent les leurs. <a href='https://github.com/Lawl1et-1/morphogen/blob/main/docs/final_report.md'>Rapport final (en anglais)</a></li>",
    ablH: "Ablations (premières règles : taches, 5 graines chacune, budget égal)",
    ablL: "<li>Mises à jour synchrones : aucune des 5 graines ne produit de taches ; les cinq font des rayures.</li><li>Population 64 × 200 générations (0,41 ± 0,02) bat 16 × 800 (0,29 ± 0,07) à budget égal.</li><li>OpenAI-ES (0,42 ± 0,10) fait à peu près jeu égal avec CMA-ES (0,40 ± 0,04) ; les deux battent l'algorithme génétique (0,34 ± 0,02).</li>",
    more: "Tous les détails, les méthodes et le code reproductible : README sur GitHub" },
};
function stored(key, allowed, fallback){
  try { const v = localStorage.getItem(key); return allowed.includes(v) ? v : fallback; }
  catch (e) { return fallback; } }
function store(key, v){ try { localStorage.setItem(key, v); } catch (e) {} }
// v2 keys: values stored by earlier versions of this page are ignored
const LANG_KEY = "morphogen.v2.lang", THEME_KEY = "morphogen.v2.theme";
let lang = stored(LANG_KEY, ["en", "fr"], "en");       // default: English
let theme = stored(THEME_KEY, ["light", "dark"], "light"); // default: light
const T = () => I18N[lang];
const LAP = [0.25,0.5,0.25, 0.5,-3,0.5, 0.25,0.5,0.25];
const SX = [-1,0,1,-2,0,2,-1,0,1].map(v=>v/8), SY = [-1,-2,-1,0,0,0,1,2,1].map(v=>v/8);
let target = Object.keys(RULES)[0], running = true, ruleKey = "new", pigment = "smooth";
// chosen rule, or the newest evolved one when this target has no such rule
const effKey = t => RULES[t][ruleKey] ? ruleKey : RULES[t].new ? 'new' : 'v1', rule = t => RULES[t][effKey(t)];
const $ = id => document.getElementById(id);
function gauss(){ let u=0,v=0; while(!u)u=Math.random(); while(!v)v=Math.random();
  return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v); }

// ---------------------------------------------------------------- NCA
class NCA {
  constructor(r){ Object.assign(this, r); this.N=this.H*this.W;
    this.s=new Float32Array(this.C*this.N); this.t=new Float32Array(this.C*this.N);
    this.p=new Float32Array(4*this.C); this.h=new Float32Array(this.Hd);
    // index of the 9 neighbours of every cell, -1 = outside (zero padding left and right)
    const {H,W}=this; this.nb=new Int32Array(9*this.N); let q=0;
    for(let y=0;y<H;y++) for(let x=0;x<W;x++) for(let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++){
      const u=this.padding==='circular' ? (x+dx+W)%W : x+dx;
      this.nb[q++]=(u<0||u>=W) ? -1 : ((y+dy+H)%H)*W+u; }
    this.reset(); }
  reset(){ for(let i=0;i<this.s.length;i++) this.s[i]=this.noise*gauss(); this.src(); }
  src(){ if(this.source===null) return; const o=this.source*this.N;
    for(let y=0;y<this.H;y++) for(let x=0;x<this.W;x++) this.s[o+y*this.W+x]=(x===0)?1:0; }
  step(fire, noise){
    const {C,Hd,W,H,N,W1,b1,W2,s,t,p,h,nb}=this; t.set(s);
    for(let y=0;y<H;y++) for(let x=0;x<W;x++){
      if(Math.random()>=fire) continue;
      for(let c=0;c<C;c++){ let a=0,gx=0,gy=0,l=0,k=0;
        for(const o=c*N, m=9*(y*W+x);k<9;k++){ const j=nb[m+k]; if(j<0) continue;
          const v=s[o+j]; gx+=SX[k]*v; gy+=SY[k]*v; l+=LAP[k]*v; }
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
  draw(img){ const bin = pigment==='bin';
    for(let i=0;i<this.N;i++){ const x=Math.min(1,Math.max(0,this.v[i]/0.35)); magma(bin ? +(x>0.5) : x, img.data, 4*i); } }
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

// ---------------------------------------------------------------- static control
class StaticNoise {  // filtered noise with the right statistics; step() does nothing on purpose
  constructor(d,H,W){ this.d=d; this.H=H; this.W=W; this.i=-1; this.v=new Uint8Array(H*W); this.reset(); }
  reset(){ this.i=(this.i+1)%this.d.img.length; const b=atob(this.d.img[this.i]);
    for(let k=0;k<this.v.length;k++) this.v[k]=(b.charCodeAt(k>>3)>>(7-(k&7)))&1; }
  step(){}
  erase(cx,cy,r){ for(let y=0;y<this.H;y++) for(let x=0;x<this.W;x++)
      if((x-cx)**2+(y-cy)**2<=r*r) this.v[y*this.W+x]=0; }
  draw(img){ for(let i=0;i<this.v.length;i++) magma(this.v[i], img.data, 4*i); }
}
// ---------------------------------------------------------------- app
let A, B, imgA, imgB; const cA=$('nca'), cB=$('ref'), xA=cA.getContext('2d'), xB=cB.getContext('2d');
let clock = 0, jumping = false;  // NCA steps since the start; fast-forward to 16 T
const T_STEPS = 256, JUMP = 16*T_STEPS;
function reference(t){ const r=rule(t); return t==='flag' ? new Wolpert(WOLPERT, r.H, r.W)
  : pigment==='static' ? new StaticNoise(STATIC[t], r.H, r.W) : new GrayScott(GS[t], r.H, r.W); }
const REF_STEPS = 24;  // classical Euler steps per NCA step
function setup(t){ target=t; const r=rule(t);
  A=new NCA(r); B = reference(t); clock = 0; jumping = false;
  for(const c of [cA,cB]){ c.width=r.W; c.height=r.H; }
  imgA=xA.createImageData(r.W,r.H); imgB=xB.createImageData(r.W,r.H);
  captions();
  document.querySelectorAll('#tabs button').forEach(b=>b.setAttribute('aria-pressed', b.dataset.t===t)); views(); }
// switches under the canvases: first / new evolved rule, smooth / binarised Gray-Scott
function views(){ $('ruleView').hidden = !RULES[target].new; $('pigView').hidden = target==='flag';
  document.querySelectorAll('[data-rule]').forEach(b=>{ b.hidden = !RULES[target][b.dataset.rule];
    b.setAttribute('aria-pressed', b.dataset.rule===effKey(target)); });
  document.querySelectorAll('[data-pig]').forEach(b=>b.setAttribute('aria-pressed', b.dataset.pig===pigment)); }
document.querySelectorAll('[data-rule]').forEach(b=>b.onclick=()=>{ if(effKey(target)===b.dataset.rule) return;
  ruleKey=b.dataset.rule; A=new NCA(rule(target)); clock=0; jumping=false; captions(); views(); });
document.querySelectorAll('[data-pig]').forEach(b=>b.onclick=()=>{ const was=pigment; pigment=b.dataset.pig;
  if((was==='static')!==(pigment==='static')) B=reference(target); captions(); views(); });
function fx(v){ return lang==='fr' ? String(v).replace(/(\d)\.(\d)/g, '$1,$2') : String(v); }
function captions(){ const t=target, r=rule(t), L=T(), S=SUMMARY[t];
  $('capN').innerHTML=`<b>${effKey(t)==='bp' ? L.trained : L.evolved}</b> (${L.targets[t]}, ${L.seed} ${r.seed}, 656 ${L.params}, ${L.score} ${fx(r.score.toFixed(2))})`;
  $('capR').innerHTML= t==='flag' ? `<b>${L.wolpert}</b> (4 ${L.params}, ${L.score} ${fx(S.smooth[0])})`
    : pigment==='static' ? `<b>${L.pigs.static}</b> (${L.staticCap}, ${L.score} ${fx(STATIC[t].score)})`
    : `<b>Gray-Scott</b> F=${fx(GS[t].F)}, k=${fx(GS[t].k)}${GS[t].ax_u!==1?', '+L.aniso:''} (${GS[t].ax_u!==1?5:4} ${L.params}, ${L.score} ${fx((pigment==='bin'?S.bin:S.smooth)[0])})`; }
for(const t of Object.keys(RULES)){ const b=document.createElement('button'); b.dataset.t=t;
  b.onclick=()=>setup(t); $('tabs').appendChild(b); }
function table(){ const L=T(), two=(a,b)=>`${fx(a)}<br><small>v3: ${fx(b)}</small>`, none='–';
  $('resHead').innerHTML = L.th.map(h=>`<th scope="col">${h}</th>`).join('');
  $('resBody').innerHTML = Object.keys(SUMMARY).map(t=>{ const r=SUMMARY[t], a=r.v1, b=r.new;
    const ok = `${a.ok} / ${a.n}` + (b ? ` → ${b.ok} / ${b.n}` : '') + (t==='flag' ? `<br><small>${L.flagOk}</small>` : '');
    const fit = b ? `${a.fit2} → ${b.fit2}` : a.fit2, fit3 = b ? `${a.fit3} → ${b.fit3}` : a.fit3;
    const cells = [ok, two(fit, fit3), two(a.s2, a.s3), b ? two(b.s2, b.s3) : none,
      t==='flag' ? fx(r.smooth[0]) : two(...r.smooth), r.bin ? two(...r.bin) : none, `${r.p_nca} / ${r.p_base}`];
    return `<tr><th scope="row">${L.targets[t]}</th>` + cells.map(c=>`<td class="num">${c}</td>`).join('') + '</tr>'; }).join(''); }
function applyLang(){ const L=T(); document.documentElement.lang=lang; document.title=L.title;
  document.querySelectorAll('[data-i18n]').forEach(el=>{ el.innerHTML=L[el.dataset.i18n]; });
  document.querySelectorAll('#tabs button').forEach(b=>{ b.textContent=L.targets[b.dataset.t]||b.dataset.t; });
  $('play').textContent = running ? L.pause : L.play;
  $('langSeg').setAttribute('aria-label', L.langGroup); $('themeSeg').setAttribute('aria-label', L.themeGroup);
  document.querySelectorAll('[data-lang]').forEach(b=>b.setAttribute('aria-pressed', b.dataset.lang===lang));
  document.querySelectorAll('[data-theme-choice]').forEach(b=>{ b.textContent=L[b.dataset.themeChoice]; });
  document.querySelectorAll('[data-rule]').forEach(b=>{ b.textContent=L.rules[b.dataset.rule]; });
  document.querySelectorAll('[data-pig]').forEach(b=>{ b.textContent=L.pigs[b.dataset.pig]; });
  $('ruleSeg').setAttribute('aria-label', L.ruleL); $('pigSeg').setAttribute('aria-label', L.pigL);
  applyTheme(); table(); if(A) captions(); labels(); }
function applyTheme(){ document.documentElement.dataset.theme=theme;
  document.querySelectorAll('[data-theme-choice]').forEach(b=>b.setAttribute('aria-pressed', b.dataset.themeChoice===theme)); }
document.querySelectorAll('[data-lang]').forEach(b=>b.onclick=()=>{ lang=b.dataset.lang; store(LANG_KEY, lang); applyLang(); });
document.querySelectorAll('[data-theme-choice]').forEach(b=>b.onclick=()=>{ theme=b.dataset.themeChoice; store(THEME_KEY, theme); applyTheme(); });
// brush: press and drag on either canvas to erase tissue (pointer events: mouse, pen and touch).
// The evolved rules regrow a hole within a few frames, so while the button is held the area under
// the pointer is erased again on every frame; regrowth starts when the button is released.
const strokes = new Map();  // canvas -> {get, x, y} while pressed
function cellsAt(canvas, e){ const r=canvas.getBoundingClientRect();
  return [(e.clientX-r.left)/r.width*canvas.width, (e.clientY-r.top)/r.height*canvas.height]; }
function brushR(canvas){ return +$('brush').value * canvas.width/96; }
for(const [c,get] of [[cA,()=>A],[cB,()=>B]]){
  c.addEventListener('pointerdown',e=>{ c.setPointerCapture(e.pointerId); e.preventDefault();
    const [x,y]=cellsAt(c,e); strokes.set(c,{get,x,y}); get().erase(x,y,brushR(c)); });
  c.addEventListener('pointermove',e=>{ const st=strokes.get(c); if(!st) return;
    const [x,y]=cellsAt(c,e), r=brushR(c), n=Math.max(1, Math.ceil(Math.hypot(x-st.x, y-st.y)/Math.max(1, r/2)));
    for(let i=1;i<=n;i++) st.get().erase(st.x+(x-st.x)*i/n, st.y+(y-st.y)*i/n, r);  // no gaps on fast strokes
    st.x=x; st.y=y; });
  const up=()=>strokes.delete(c);
  c.addEventListener('pointerup',up); c.addEventListener('pointercancel',up); c.addEventListener('lostpointercapture',up); }
$('play').onclick=()=>{ running=!running; $('play').textContent=running?T().pause:T().play; };
$('reset').onclick=()=>{ A.reset(); B.reset(); clock=0; jumping=false; };
// past 16 T already: start again from a new random state
$('jump').onclick=()=>{ jumping=!jumping; if(jumping && clock>=JUMP){ A.reset(); B.reset(); clock=0; } };
$('cut').onclick=()=>{ const r=rule(target);
  if(target==='flag'){ for(const m of [A,B]) for(let x=r.W/3;x<2*r.W/3;x+=2) for(let y=0;y<r.H;y+=2) m.erase(x,y,2); }
  else { A.erase(r.W/2,r.H/2,r.W/4); B.erase(r.W/2,r.H/2,r.W/4); } };
function labels(){ $('spV').textContent=$('speed').value; $('nzV').textContent=fx(($('noise').value/1000).toFixed(3));
  $('brV').textContent=$('brush').value; $('frV').textContent=fx(($('fire').value/100).toFixed(2)); }
document.querySelectorAll('input').forEach(i=>i.oninput=labels); labels();
function frame(){ const nz=$('noise').value/1000, fr=$('fire').value/100, one=()=>{ A.step(fr, nz); B.step(REF_STEPS, nz); clock++; };
  if(jumping){ const t0=performance.now(); while(clock<JUMP && performance.now()-t0<60) one(); if(clock>=JUMP) jumping=false; }
  else if(running) for(let i=+$('speed').value;i>0;i--) one();
  $('jump').textContent = jumping ? T().stop : T().jump;
  $('clock').textContent = `${T().clock}${lang==='fr'?' ':''}: ${fx((clock/T_STEPS).toFixed(1))} T (${T().clockT})`;
  for(const [c,st] of strokes) st.get().erase(st.x, st.y, brushR(c));  // held brush keeps the hole open
  A.draw(imgA); xA.putImageData(imgA,0,0); B.draw(imgB); xB.putImageData(imgB,0,0);
  requestAnimationFrame(frame); }
applyLang(); setup(target); frame();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    export()
