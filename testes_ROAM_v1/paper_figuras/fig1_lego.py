#!/usr/bin/env python3
"""Figura 1 (ROAM): modelos com parametros -> catalogo generico na prateleira -> grupos Lego.
Gera fig1_lego.svg (preview/PDF) e fig1_lego.drawio (editavel) a partir da MESMA lista de formas."""
from xml.sax.saxutils import escape, quoteattr
import sys

W, H = 1012, 430
SANS = "Helvetica, Arial, sans-serif"
MONO = "Courier New, monospace"

C = {  # fill, stroke
    "conv": ("#5B8FD1", "#1F3F66"),
    "relu": ("#F39A3D", "#7A4310"),
    "pool": ("#62B356", "#2C5E25"),
    "gap":  ("#AE5CC0", "#55225F"),
    "recv": ("#D9D9D9", "#555555"),
}
INK = "#111111"
GRAY = "#777777"

shapes = []  # dicts


def rect(x, y, w, h, fill="none", stroke=INK, sw=1.2, rx=0, dash=False, text=None,
         fs=13, bold=False, font=SANS, valign="middle", align="center", color=INK):
    shapes.append(dict(k="rect", x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, sw=sw, rx=rx,
                       dash=dash, text=text, fs=fs, bold=bold, font=font, valign=valign,
                       align=align, color=color))


def text(x, y, w, h, s, fs=13, bold=False, font=SANS, align="center", valign="middle",
         color=INK, italic=False):
    shapes.append(dict(k="text", x=x, y=y, w=w, h=h, s=s, fs=fs, bold=bold, font=font,
                       align=align, valign=valign, color=color, italic=italic))


def note(x, y, w, h, s, fs=11):
    shapes.append(dict(k="note", x=x, y=y, w=w, h=h, s=s, fs=fs))


def line(pts, dash=False, arrow=True, sw=1.3, color=INK):
    shapes.append(dict(k="line", pts=pts, dash=dash, arrow=arrow, sw=sw, color=color))


def studs(x, y, w, kind, n=None, skip=None):
    """studs on top edge of a brick at (x,y) with width w."""
    fill, stroke = C[kind]
    if n is None:
        n = 2
    sw_ = 12 if kind != "recv" else 10
    sh = 6 if kind != "recv" else 5
    out = []
    for i in range(n):
        cx = x + w * (2 * i + 1) / (2 * n)
        if skip and skip(cx):
            continue
        out.append(cx)
        rect(cx - sw_ / 2, y - sh, sw_, sh + 1, fill=fill, stroke=stroke, sw=1.0, rx=1.5)
    return out


def brick(x, y, w, h, kind, label, sub=None, subfont=SANS, nstuds=2, fs=14, subfs=11):
    fill, stroke = C[kind]
    studs(x, y, w, kind, nstuds)
    rect(x, y, w, h, fill=fill, stroke=stroke, sw=1.2, rx=2)
    if sub:
        text(x, y + 3, w, h * 0.5, label, fs=fs, bold=True)
        text(x, y + h * 0.5, w, h * 0.45, sub, fs=subfs, font=subfont)
    else:
        text(x, y, w, h, label, fs=fs, bold=True)


def block(x, y, w, h, kind, label, sub=None):
    fill, stroke = C[kind]
    rect(x, y, w, h, fill=fill, stroke=stroke, sw=1.2, rx=2)
    if sub:
        text(x, y + 2, w, h * 0.52, label, fs=14, bold=True)
        text(x, y + h * 0.5, w, h * 0.46, sub, fs=11)
    else:
        text(x, y, w, h, label, fs=14, bold=True)


# ---------------- titles ----------------
text(0, 2, 312, 24, "(a) Models", fs=17)
text(470, 2, 250, 24, "(b) Operators on the shelf", fs=17)
text(748, 2, 250, 24, "(c) Execution groups", fs=17)

# ---------------- (a) models with per-step parameters ----------------
def model_row(x0, y, w, gap, steps, name):
    text(x0, y - 26, 120, 22, name, fs=15, align="left")
    xs = []
    for i, (kind, lab, sub) in enumerate(steps):
        x = x0 + i * (w + gap)
        block(x, y, w, 50, kind, lab, sub)
        xs.append(x)
        if i:
            line([(x - gap + 1, y + 25), (x - 1, y + 25)], sw=1.1)
    return xs

model_row(4, 84, 66, 10, [("conv", "Conv", "3×3, 64"), ("relu", "ReLU", None),
                          ("conv", "Conv", "1×1, 128"), ("gap", "GAP", None)], "Model A")
model_row(4, 274, 54, 9, [("conv", "Conv", "7×7/2, 32"), ("relu", "ReLU", None),
                          ("pool", "Pool", "3×3/2"), ("conv", "Conv", "3×3, 256"),
                          ("gap", "GAP", None)], "Model B")
text(4, 142, 300, 18, "same operation, different parameters and weights", fs=11,
     italic=True, color=GRAY, align="left")
text(4, 332, 300, 18, "steps 1 and 4: Conv with different shapes", fs=11,
     italic=True, color=GRAY, align="left")

# ---------------- model descriptions (DFG files) ----------------
rect(318, 44, 146, 330, fill="#F2F2F2", stroke=GRAY, sw=1.0, dash=True)
text(318, 46, 146, 18, "Model descriptions", fs=12)
text(318, 61, 146, 16, "(DFG + weights)", fs=11, color=GRAY)
note(326, 84, 130, 96, ["1 Conv k3 c64", "   W: A1.bin", "2 ReLU", "3 Conv k1 c128",
                        "   W: A3.bin", "4 GAP"])
note(326, 254, 130, 108, ["1 Conv k7 s2 c32", "   W: B1.bin", "2 ReLU", "3 Pool k3 s2",
                          "4 Conv k3 c256", "   W: B4.bin", "5 GAP"])

# ---------------- (b) shelf with generic operators ----------------
sx, sy = 482, 196
bw, bh, bg = 50, 56, 4
for i, (kind, lab, sub) in enumerate([("conv", "Conv", "k,s,c,W"), ("relu", "ReLU", "x"),
                                      ("pool", "Pool", "k,s"), ("gap", "GAP", "x")]):
    brick(sx + i * (bw + bg), sy, bw, bh, kind, lab, sub, subfont=MONO, subfs=11)
plank_x, plank_w = sx - 10, 4 * bw + 3 * bg + 20
rect(plank_x, sy + bh, plank_w, 9, fill="#C8C8C8", stroke="#555555", sw=1.1, rx=1)
rect(plank_x + 14, sy + bh + 9, 8, 18, fill="#C8C8C8", stroke="#555555", sw=1.1)
rect(plank_x + plank_w - 22, sy + bh + 9, 8, 18, fill="#C8C8C8", stroke="#555555", sw=1.1)
text(460, sy + bh + 30, 250, 18, "generic implementations, compiled once", fs=12)
text(460, sy + bh + 47, 250, 18, "parameters come from the DFG at run time", fs=11,
     italic=True, color=GRAY)

# required operation types (DFG -> shelf)
line([(464, 158), (587, 158), (587, sy - 10)], dash=True, color=GRAY)
text(466, 138, 240, 18, "required operation types", fs=12, color=INK)

# ---------------- (c) execution groups as Lego ----------------
GX, GW = 748, 250


def group(y, title, parts):
    rect(GX, y, GW, 136, fill="#F2F2F2", stroke=GRAY, sw=1.0, dash=True)
    text(GX, y + 4, GW, 20, title, fs=14)
    px, pw = GX + 12, GW - 24
    by, bh_ = y + 46, 50
    plate_y = by + bh_
    # bricks flush, like snapped Lego
    x = px
    covered = []
    for kind, lab, sub in parts:
        w = 56
        brick(x, by, w, bh_, kind, lab, sub, subfs=10)
        covered.append((x, x + w))
        x += w
    # baseplate = receiver; studs only where nothing is snapped on
    fill, stroke = C["recv"]
    studs(px, plate_y, pw, "recv", n=12,
          skip=lambda cx: any(a - 2 <= cx <= b + 2 for a, b in covered))
    rect(px, plate_y, pw, 26, fill=fill, stroke=stroke, sw=1.2, rx=2)
    text(px, plate_y, pw, 26, "Receiver (base): follows the DFG", fs=12)
    return plate_y

p1 = group(42, "Group 1 — supports Model A",
           [("conv", "Conv", "steps 1, 3"), ("relu", "ReLU", "step 2"), ("gap", "GAP", "step 4")])
p2 = group(236, "Group 2 — supports Model B",
           [("conv", "Conv", "steps 1, 4"), ("relu", "ReLU", "step 2"),
            ("pool", "Pool", "step 3"), ("gap", "GAP", "step 5")])

# shelf -> groups (select and snap)
line([(plank_x + plank_w + 2, sy + 12), (GX - 2, 112)], sw=1.6)
line([(plank_x + plank_w + 2, sy + 40), (GX - 2, 304)], sw=1.6)
text(622, 168, 92, 18, "select &amp; snap", fs=12, align="center")

# DFG -> receivers (parameters & weights per step)
line([(456, 100), (476, 100), (476, 36), (1006, 36), (1006, p1 + 13), (GX + GW - 12, p1 + 13)], dash=True, color=GRAY)
line([(456, 340), (476, 340), (476, 404), (1006, 404), (1006, p2 + 13), (GX + GW - 12, p2 + 13)], dash=True, color=GRAY)
text(480, 406, 250, 18, "parameters and weights for each step", fs=12)
text(480, 38, 250, 18, "parameters and weights for each step", fs=12)


# ======================= writers =======================
def lines_of(s):
    return s.split("<br>") if isinstance(s, str) else s


def svg():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         '<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>',
         f'<rect width="{W}" height="{H}" fill="white"/>']

    def txt(x, y, w, h, s, fs, bold=False, font=SANS, align="center", valign="middle",
            color=INK, italic=False):
        ls = [l.replace("&amp;", "&") for l in lines_of(s)]
        lh = fs * 1.2
        if valign == "middle":
            y0 = y + h / 2 - lh * (len(ls) - 1) / 2
        else:
            y0 = y + fs
        anchor = {"center": "middle", "left": "start"}[align]
        tx = x + w / 2 if align == "center" else x + 4
        for i, l in enumerate(ls):
            o.append(f'<text x="{tx:.1f}" y="{y0 + i * lh:.1f}" font-family="{font}" font-size="{fs}" '
                     f'{"font-weight=\"bold\" " if bold else ""}{"font-style=\"italic\" " if italic else ""}'
                     f'fill="{color}" text-anchor="{anchor}" dominant-baseline="central" xml:space="preserve">{escape(l)}</text>')

    for s in shapes:
        if s["k"] == "rect":
            o.append(f'<rect x="{s["x"]}" y="{s["y"]}" width="{s["w"]}" height="{s["h"]}" rx="{s["rx"]}" '
                     f'fill="{s["fill"]}" stroke="{s["stroke"]}" stroke-width="{s["sw"]}"'
                     f'{" stroke-dasharray=\"5,3\"" if s["dash"] else ""}/>')
            if s["text"]:
                txt(s["x"], s["y"], s["w"], s["h"], s["text"], s["fs"], s["bold"], s["font"])
        elif s["k"] == "text":
            txt(s["x"], s["y"], s["w"], s["h"], s["s"], s["fs"], s["bold"], s["font"], s["align"],
                s["valign"], s["color"], s["italic"])
        elif s["k"] == "note":
            x, y, w, h, f = s["x"], s["y"], s["w"], s["h"], 12
            o.append(f'<path d="M{x},{y} H{x + w - f} L{x + w},{y + f} V{y + h} H{x} Z" fill="#E4E4E4" stroke="#333" stroke-width="1.1"/>')
            o.append(f'<path d="M{x + w - f},{y} V{y + f} H{x + w}" fill="#C8C8C8" stroke="#333" stroke-width="1.1"/>')
            lh = 14
            for i, l in enumerate(s["s"]):
                o.append(f'<text x="{x + 6}" y="{y + 14 + i * lh}" font-family="{MONO}" font-size="{s["fs"]}" '
                         f'font-weight="bold" fill="{INK}" xml:space="preserve">{escape(l)}</text>')
        elif s["k"] == "line":
            d = " ".join(f'{"M" if i == 0 else "L"}{x},{y}' for i, (x, y) in enumerate(s["pts"]))
            o.append(f'<path d="{d}" fill="none" stroke="{s["color"]}" stroke-width="{s["sw"]}"'
                     f'{" stroke-dasharray=\"5,3\"" if s["dash"] else ""}'
                     f'{" marker-end=\"url(#ah)\"" if s["arrow"] else ""}/>')
    o.append("</svg>")
    return "\n".join(o)


def drawio():
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    n = [2]

    def nid():
        n[0] += 1
        return f"c{n[0]}"

    def fontstyle(bold, italic):
        return (1 if bold else 0) + (2 if italic else 0)

    def htmlval(s):
        return "<br>".join(escape(l.replace("&amp;", "&")) for l in lines_of(s))

    for s in shapes:
        if s["k"] == "rect":
            st = (f'rounded={1 if s["rx"] else 0};whiteSpace=wrap;html=1;'
                  f'fillColor={s["fill"] if s["fill"] != "none" else "none"};strokeColor={s["stroke"]};'
                  f'strokeWidth={s["sw"]};dashed={1 if s["dash"] else 0};absoluteArcSize=1;arcSize={2 * s["rx"]};')
            cells.append(f'<mxCell id="{nid()}" value="" style={quoteattr(st)} vertex="1" parent="1">'
                         f'<mxGeometry x="{s["x"]}" y="{s["y"]}" width="{s["w"]}" height="{s["h"]}" as="geometry"/></mxCell>')
        elif s["k"] == "text":
            st = (f'text;html=1;whiteSpace=wrap;align={s["align"]};verticalAlign={s["valign"]};'
                  f'fontSize={s["fs"]};fontFamily={s["font"].split(",")[0]};fontColor={s["color"]};'
                  f'fontStyle={fontstyle(s["bold"], s["italic"])};spacing=0;')
            cells.append(f'<mxCell id="{nid()}" value={quoteattr(htmlval(s["s"]))} style={quoteattr(st)} vertex="1" parent="1">'
                         f'<mxGeometry x="{s["x"]}" y="{s["y"]}" width="{s["w"]}" height="{s["h"]}" as="geometry"/></mxCell>')
        elif s["k"] == "note":
            st = (f'shape=note;size=12;whiteSpace=wrap;html=1;fillColor=#E4E4E4;strokeColor=#333333;'
                  f'align=left;verticalAlign=top;spacingLeft=4;spacingTop=0;fontFamily=Courier New;'
                  f'fontSize={s["fs"]};fontStyle=1;')
            val = "<br>".join(escape(l).replace(" ", "&nbsp;") for l in s["s"])
            cells.append(f'<mxCell id="{nid()}" value={quoteattr(val)} style={quoteattr(st)} vertex="1" parent="1">'
                         f'<mxGeometry x="{s["x"]}" y="{s["y"]}" width="{s["w"]}" height="{s["h"]}" as="geometry"/></mxCell>')
        elif s["k"] == "line":
            pts = s["pts"]
            st = (f'html=1;edgeStyle=none;rounded=0;endArrow={"block;endFill=1" if s["arrow"] else "none"};'
                  f'endSize=5;dashed={1 if s["dash"] else 0};strokeColor={s["color"]};strokeWidth={s["sw"]};')
            mids = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
            cells.append(f'<mxCell id="{nid()}" value="" style={quoteattr(st)} edge="1" parent="1">'
                         f'<mxGeometry relative="1" as="geometry">'
                         f'<mxPoint x="{pts[0][0]}" y="{pts[0][1]}" as="sourcePoint"/>'
                         f'<mxPoint x="{pts[-1][0]}" y="{pts[-1][1]}" as="targetPoint"/>'
                         f'{"<Array as=\"points\">" + mids + "</Array>" if mids else ""}'
                         f'</mxGeometry></mxCell>')
    body = "".join(cells)
    return (f'<mxfile host="app.diagrams.net"><diagram name="Fig1-ROAM" id="fig1">'
            f'<mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="2" guides="1" page="1" pageWidth="{W}" '
            f'pageHeight="{H}" math="0" shadow="0"><root>{body}</root></mxGraphModel></diagram></mxfile>')


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    open(f"{out}/fig1_lego.svg", "w").write(svg())
    open(f"{out}/fig1_lego.drawio", "w").write(drawio())
    print("ok", len(shapes), "shapes")
