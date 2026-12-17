"""Render a simple draw.io file (boxes with HTML labels, orthogonal arrows) as one HTML page, for a preview image.

  python bench/v3/drawio_to_html.py bench/v3/benchmark_pipeline.drawio OUT.html
Then a headless browser can take the picture:
  msedge --headless --screenshot=OUT.png --window-size=W,H OUT.html      (W, H are printed)
Not a full draw.io renderer: rectangles, rounded boxes, document shapes (drawn as plain boxes), text cells, arrows
with exit / entry points and waypoints. The .drawio file stays the source; open it in draw.io to edit.
"""
import html
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def style_of(cell):
    d = {}
    for part in (cell.get("style") or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k] = v
        elif part:
            d[part] = "1"
    return d


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    root = ET.parse(src).getroot()
    model = root.find(".//mxGraphModel")
    W, H = int(model.get("pageWidth")), int(model.get("pageHeight"))
    cells = {c.get("id"): c for c in root.iter("mxCell")}
    box = {}

    def geom(cid):
        if cid in box:
            return box[cid]
        c = cells[cid]
        g = c.find("mxGeometry")
        x, y, w, h = (float(g.get(k, 0)) for k in ("x", "y", "width", "height"))
        p = c.get("parent")
        if p in cells and cells[p].get("vertex") == "1":
            px, py, _, _ = geom(p)
            x, y = x + px, y + py
        box[cid] = (x, y, w, h)
        return box[cid]

    divs, svg = [], []
    for cid, c in cells.items():
        if c.get("vertex") != "1" or c.find("mxGeometry") is None:
            continue
        x, y, w, h = geom(cid)
        s = style_of(c)
        fill = s.get("fillColor", "none")
        stroke = s.get("strokeColor", "none")
        css = [f"left:{x}px;top:{y}px;width:{w}px;height:{h}px", f"font-size:{s.get('fontSize', '11')}px",
               f"color:{s.get('fontColor', '#000000')}", f"text-align:{s.get('align', 'center')}",
               f"justify-content:{ {'top': 'flex-start', 'bottom': 'flex-end'}.get(s.get('verticalAlign'), 'center') }",
               f"background:{'transparent' if fill == 'none' else fill}",
               f"border:{'0' if stroke == 'none' else ('1px ' + ('dashed ' if s.get('dashed') == '1' else 'solid ') + stroke)}",
               f"border-radius:{6 if s.get('rounded') == '1' else 0}px",
               f"padding:{4 if s.get('verticalAlign') == 'top' else 0}px {s.get('spacingRight', '4')}px 0 {s.get('spacingLeft', '4')}px"]
        if s.get("fontStyle") == "1":
            css.append("font-weight:bold")
        if s.get("shape") == "document":
            css.append("border-radius:0 0 14px 14px / 0 0 8px 8px")
        divs.append(f'<div class="c" style="{";".join(css)}"><div>{c.get("value") or ""}</div></div>')

    def side_point(b, fx, fy):
        return b[0] + fx * b[2], b[1] + fy * b[3]

    for cid, c in cells.items():
        if c.get("edge") != "1":
            continue
        s = style_of(c)
        a, b = geom(c.get("source")), geom(c.get("target"))
        way = [(float(p.get("x")), float(p.get("y"))) for p in c.find("mxGeometry").iter("mxPoint")]
        if "exitX" in s:
            p0 = side_point(a, float(s["exitX"]), float(s["exitY"]))
            p1 = side_point(b, float(s["entryX"]), float(s["entryY"]))
        else:                                                   # facing sides, on the shared middle line
            lo, hi = max(a[0], b[0]), min(a[0] + a[2], b[0] + b[2])
            if hi > lo:                                         # stacked: vertical arrow
                mx = (lo + hi) / 2
                down = b[1] >= a[1]
                p0, p1 = (mx, a[1] + a[3] if down else a[1]), (mx, b[1] if down else b[1] + b[3])
            else:
                lo, hi = max(a[1], b[1]), min(a[1] + a[3], b[1] + b[3])
                my = (lo + hi) / 2 if hi > lo else a[1] + a[3] / 2
                right = b[0] >= a[0]
                p0, p1 = (a[0] + a[2] if right else a[0], my), (b[0] if right else b[0] + b[2], my)
        pts = [p0]
        vertical_first = "exitY" in s and float(s["exitY"]) in (0.0, 1.0)
        for q in way + [p1]:
            px, py = pts[-1]
            if abs(q[0] - px) > 0.5 and abs(q[1] - py) > 0.5:   # elbow
                last = q is p1
                enter_vertical = "entryY" in s and float(s["entryY"]) in (0.0, 1.0)
                if (last and enter_vertical) or (not last and not vertical_first and len(pts) == 1):
                    pts.append((q[0], py))
                elif len(pts) == 1 and vertical_first and last:
                    mid = (py + q[1]) / 2
                    pts += [(px, mid), (q[0], mid)]
                else:
                    pts.append((px, q[1]) if (len(pts) == 1 and vertical_first) or last else (q[0], py))
            pts.append(q)
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6 4"' if s.get("dashed") == "1" else ""
        svg.append(f'<polyline points="{d}" fill="none" stroke="{s.get("strokeColor", "#333")}" stroke-width="1.3"'
                   f'{dash} marker-end="url(#a)"/>')
        if c.get("value"):
            segs = list(zip(pts, pts[1:]))
            (x0, y0), (x1, y1) = max(segs, key=lambda sg: abs(sg[0][0] - sg[1][0]) + abs(sg[0][1] - sg[1][1]))
            divs.append(f'<div class="l" style="left:{(x0 + x1) / 2}px;top:{(y0 + y1) / 2}px">{c.get("value")}</div>')

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(src.name)}</title><style>
body{{margin:0;background:#ffffff;font-family:Helvetica,Arial,sans-serif}}
#p{{position:relative;width:{W}px;height:{H}px;overflow:hidden}}
.c{{position:absolute;box-sizing:border-box;display:flex;flex-direction:column;line-height:1.25;overflow:hidden}}
.c>div{{width:100%}}
.l{{position:absolute;transform:translate(-50%,-50%);background:#ffffff;font-size:11px;padding:0 3px;white-space:nowrap}}
svg{{position:absolute;left:0;top:0}}
</style></head><body><div id="p">
{chr(10).join(d for d in divs if 'class="c"' in d)}
<svg width="{W}" height="{H}"><defs><marker id="a" markerWidth="9" markerHeight="8" refX="8" refY="4" orient="auto">
<path d="M0,0 L9,4 L0,8 z" fill="#333333"/></marker></defs>
{chr(10).join(svg)}</svg>
{chr(10).join(d for d in divs if 'class="l"' in d)}
</div></body></html>"""
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {out}  window-size={W},{H}")


if __name__ == "__main__":
    main()
