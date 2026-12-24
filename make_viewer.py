"""
make_viewer.py -- build cube3d.html (cube lab: 3D cube, ring map, score, photo input, solver) from cube3d_template.html.

The move tables, sticker geometry and slot tables are inlined from cube_core.tables_doc(),
so the viewer never re-derives move logic: Python stays the single source of truth.

  python make_viewer.py            -> cube3d.html (double-click to open; needs internet for three.js + fonts)
  python make_viewer.py --out DIR
"""
import argparse
from pathlib import Path

import cube_core as cc

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()
    tpl = (HERE / "cube3d_template.html").read_text(encoding="utf-8")
    if "__CUBE_TABLES__" not in tpl:
        raise SystemExit("template marker __CUBE_TABLES__ missing")
    print("[1/2] inlining tables from cube_core ...")
    from state_entropy import S_BITS
    if "__S_BITS__" not in tpl:
        raise SystemExit("template marker __S_BITS__ missing")
    html = tpl.replace("__CUBE_TABLES__", cc.tables_json()).replace("__S_BITS__", str([round(float(x), 4) for x in S_BITS]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cube3d.html"
    path.write_text(html, encoding="utf-8")
    print(f"[2/2] wrote {path}  ({path.stat().st_size / 1024:.1f} KB) -- open it in a browser")


if __name__ == "__main__":
    main()
