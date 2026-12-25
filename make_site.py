"""
make_site.py -- build the project pages.

  python make_site.py   -> index.html          front page (from index_template.html)
                        -> genealogy.html      machine learning genealogy (from genealogy_template.html)
                        -> ML_GENEALOGY.md     the same genealogy, readable on GitHub

Inlined, so the page needs no server:
  move tables       cube_core.tables_doc()
  score S(d)        state_entropy.S_BITS
  goals, log        project_log.json   (edit by hand)
  solver results    models/solve_bench_*_meta.json + .csv, and *_twophase_t*.csv
  training curves   models/*_log.csv with a J_mean_walk30 column
  depth model       models/depth_model_eval.csv   (if present)
  state paths       newest results/paths/*_exact_summary.csv, else *_SYNTH*_summary.csv   (if present)
  routes            newest results/paths/*_exact_by_distance.csv   (if present)
  genealogy         ml_genealogy.json  (edit by hand; checked for broken parents and missing evidence files)
Run it after every experiment (pipeline stage 9) and commit the outputs.
"""
import csv
import json
from datetime import date
from pathlib import Path

import cube_core as cc
import state_entropy as se

HERE = Path(__file__).resolve().parent


def rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def bench_table():
    out = []
    for mp in sorted((HERE / "models").glob("solve_bench_*_meta.json")):
        cp = mp.with_name(mp.name.replace("_meta.json", ".csv"))
        meta = json.loads(mp.read_text())
        if not cp.exists() or meta.get("mode") != "BWAS":
            continue
        R = rows(cp)
        ok = [r for r in R if r["solved"] == "1"]
        if len(R) < meta["bench"] or not ok:
            continue                                                 # unfinished run
        lam = meta["lam"] if isinstance(meta["lam"], list) else [meta["lam"]]
        out.append({"when": meta["created"][:10], "name": f"Learned, λ = {' and '.join(f'{x:g}' for x in lam)}"
                    + f", {meta['N']:,} per step" + (", exact endgame" if meta.get("endgame_K") else "")
                    + (f", hard set ({meta['kmin']} to {meta['kmax']} moves)" if meta["kmin"] > 1 else ""),
                    "model": Path(meta["model"]).stem.replace("_model", "") + f" {meta.get('model_iters') or 0:,} iters",
                    "solved": f"{len(ok)}/{len(R)}", "mean_len": sum(int(r["sol_len"]) for r in ok) / len(ok),
                    "secs": sum(float(r["secs"]) for r in R) / len(R),
                    "seed": meta["seed"]})
        for tp in sorted(cp.parent.glob(cp.stem + "_twophase_t*.csv")):
            T = rows(tp)
            out.append({"when": meta["created"][:10], "name": f"Kociemba two-phase, {tp.stem.split('_t')[-1]} s limit",
                        "model": "reference", "solved": f"{len(T)}/{len(T)}",
                        "mean_len": sum(int(r["ref_len"]) for r in T) / len(T),
                        "secs": sum(float(r["ref_secs"]) for r in T) / len(T), "seed": meta["seed"]})
    return out


def training_curves():
    out = []
    for p in sorted((HERE / "models").glob("*_log.csv")):
        R = rows(p)
        if R and R[0].get("J_mean_walk30"):
            step = max(1, len(R) // 120)
            keep = R[::step] + ([R[-1]] if (len(R) - 1) % step else [])
            out.append({"name": {"ctg": "J4, 1024 wide", "ctg_wide": "J5, 5000 wide"}.get(p.stem.replace("_log", ""), p.stem.replace("_log", "")), "pts": [[int(r["iter"]), float(r["J_mean_walk30"])] for r in keep]})
    return out[:2]


def genealogy():
    """Load and check ml_genealogy.json."""
    g = json.loads((HERE / "ml_genealogy.json").read_text(encoding="utf-8"))
    ids, lines = [e["id"] for e in g["entries"]], {x["id"] for x in g["lines"]}
    bad = [f"duplicate id {i}" for i in set(ids) if ids.count(i) > 1]
    for n, e in enumerate(g["entries"]):
        if e["id"][0] not in lines:
            bad.append(f"{e['id']}: unknown line")
        if e["parent"] and e["parent"] not in ids[:n]:
            bad.append(f"{e['id']}: parent {e['parent']} must come before it")
        if e["status"] not in ("kept", "superseded", "planned"):
            bad.append(f"{e['id']}: status {e['status']!r}")
        if e["status"] == "planned" and not e.get("test"):
            bad.append(f"{e['id']}: planned, so it needs a test")
        if e["status"] != "planned" and not (e["measured"] and e["learned"] and e["date"]):
            bad.append(f"{e['id']}: finished, so it needs date, measured and learned")
        if e["evidence"] and not (HERE / e["evidence"]).exists():
            bad.append(f"{e['id']}: evidence file {e['evidence']} not found")
    if bad:
        raise SystemExit("ml_genealogy.json:\n  " + "\n  ".join(bad))
    return g


def genealogy_md(g):
    out = ["# Machine learning genealogy", "", "What each iteration changed, what it measured and what we learned.",
           "Generated from `ml_genealogy.json` by `make_site.py`; edit the JSON, not this file.",
           "All scrambles are synthetic (computer-generated).", ""]
    for ln in g["lines"]:
        out += [f"## {ln['id']}: {ln['name']}", "", ln["goal"], ""]
        for e in (x for x in g["entries"] if x["id"][0] == ln["id"]):
            src = f", from {e['parent']}" if e["parent"] else ""
            out += [f"### {e['id']}: {e['title']}", "", f"*{e['status']}{', ' + e['date'] if e['date'] else ''}{src}*", "",
                    f"- **Changed:** {e['changed']}"]
            out += [f"- **{k.capitalize()}:** {e[k]}" for k in ("measured", "learned", "test") if e.get(k)]
            if e["evidence"]:
                out.append(f"- **Evidence:** [`{e['evidence']}`]({e['evidence']})")
            out.append("")
    return "\n".join(out)


def main():
    print("[1/3] reading results ...")
    log = json.loads((HERE / "project_log.json").read_text(encoding="utf-8"))
    data = {"built": date.today().isoformat(), "S": [round(float(x), 3) for x in se.S_BITS], "Smax": round(cc.LOG2_GROUP, 2),
            "counts": [str(c) for c in se.COUNTS], "board": log["board"], "log": log["log"],
            "bench": bench_table(), "curves": training_curves(), "depth": None, "paths": None}
    dp = HERE / "models" / "depth_model_eval.csv"
    if dp.exists():
        data["depth"] = [[int(r["k"]), float(r["mean_k_hat"]), float(r["mean_H_post_bits"])] for r in rows(dp)]
    pd = HERE / "results" / "paths"
    ps = sorted(pd.glob("*_exact_summary.csv")) or sorted(pd.glob("*_SYNTH*_summary.csv"))      # exact results win
    bd = sorted(pd.glob("*_exact_by_distance.csv"))
    data["routes"] = [[int(r["d"]), 100 * float(r["frac_single"]), int(r["n"])] for r in rows(bd[-1])] if bd else None
    if ps:
        R = rows(ps[-1])
        data["paths"] = {"n": int(R[0]["n"]), "file": ps[-1].name,
                         "rows": [[int(r["k"]), float(r["mean_S_lo_bits"]), float(r["mean_S_hi_bits"])] for r in R]}
    print(f"      {len(data['bench'])} solver runs, {len(data['curves'])} training curves, "
          f"depth model: {'yes' if data['depth'] else 'not yet'}, state paths: {'yes' if data['paths'] else 'not yet'}, routes: {'yes' if data['routes'] else 'not yet'}")
    print("[2/3] filling the template ...")
    html = (HERE / "index_template.html").read_text(encoding="utf-8")
    for mark, val in (("__CUBE_TABLES__", cc.tables_json()), ("__SITE_DATA__", json.dumps(data, ensure_ascii=False))):
        if html.count(mark) != 1:
            raise SystemExit(f"index_template.html must contain {mark} exactly once")
        html = html.replace(mark, val.replace("</", "<\\/"))
    g = genealogy()
    page = (HERE / "genealogy_template.html").read_text(encoding="utf-8")
    if page.count("__GENEALOGY__") != 1:
        raise SystemExit("genealogy_template.html must contain __GENEALOGY__ exactly once")
    (HERE / "genealogy.html").write_text(page.replace("__GENEALOGY__", json.dumps(g, ensure_ascii=False).replace("</", "<\\/")),
                                         encoding="utf-8")
    (HERE / "ML_GENEALOGY.md").write_text(genealogy_md(g), encoding="utf-8")
    done = sum(e["status"] != "planned" for e in g["entries"])
    print(f"      genealogy: {len(g['entries'])} entries, {done} finished, {len(g['entries']) - done} planned")
    out = HERE / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"[3/3] wrote genealogy.html, ML_GENEALOGY.md, {out}  ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
