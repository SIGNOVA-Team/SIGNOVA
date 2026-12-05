"""Original SVG illustrations. All are conceptual drawings, never model output.

Every function returns one line of markup so Streamlit's Markdown parser keeps it as HTML.
Animation classes live in theme.css.
"""
from __future__ import annotations

# 21 hand landmarks in MediaPipe order (illustrative positions).
POINTS = ((205, 400), (150, 370), (112, 328), (84, 288), (60, 255),
          (158, 262), (138, 196), (126, 150), (116, 108),
          (202, 250), (198, 172), (196, 120), (195, 72),
          (243, 260), (256, 190), (264, 144), (270, 102),
          (280, 285), (308, 236), (325, 203), (340, 170))
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
TIPS = (4, 8, 12, 16, 20)


def _hand(animate: bool = True) -> str:
    bones = "".join(
        f'<line class="{"bone" if animate else ""}" pathLength="1" style="animation-delay:{i * .045:.2f}s" '
        f'x1="{POINTS[a][0]}" y1="{POINTS[a][1]}" x2="{POINTS[b][0]}" y2="{POINTS[b][1]}"/>'
        for i, (a, b) in enumerate(BONES))
    joints = "".join(
        f'<circle class="{"joint" if animate else "node"}" style="animation-delay:{.3 + i * .04:.2f}s" '
        f'cx="{x}" cy="{y}" r="{8 if i in TIPS else 5.5}" fill="{"#3ee6e0" if i in TIPS else "#cfc4ff"}"/>'
        for i, (x, y) in enumerate(POINTS))
    return f'<g stroke="#8b7cf6" stroke-width="3" stroke-linecap="round">{bones}</g><g>{joints}</g>'


def small_hand() -> str:
    return f'<svg viewBox="40 50 320 370" aria-hidden="true">{_hand(False)}</svg>'


def hero(arabic: bool = False) -> str:
    layers = ((430, (150, 230, 310)), (500, (110, 190, 270, 350)))
    flows = "".join(
        f'<path class="flow" d="M{POINTS[t][0]} {POINTS[t][1]} C 360 {POINTS[t][1]} 350 {y} 430 {y}"/>'
        for t, y in zip(TIPS, (150, 150, 230, 310, 310)))
    mesh = "".join(f'<line x1="430" y1="{a}" x2="500" y2="{b}"/>' for a in layers[0][1] for b in layers[1][1])
    nodes = "".join(f'<circle class="node" style="animation-delay:{(x + y) % 11 / 5}s" cx="{x}" cy="{y}" r="9"/>'
                    for x, ys in layers for y in ys)
    out = "".join(f'<path class="flow" d="M500 {y} C 540 {y} 540 230 575 230"/>' for y in layers[1][1])
    word = "معنى" if arabic else "meaning"
    labels = ("حركة", "نقاط اليد", "المعالجة", "نص") if arabic else ("Gesture", "Landmarks", "Processing", "Text")
    legend = "".join(f'<text x="{x}" y="465" text-anchor="middle">{t}</text>' for x, t in zip((80, 230, 465, 640), labels))
    ghost = "".join(f'<ellipse cx="205" cy="240" rx="{r}" ry="{r * 1.15:.0f}"/>' for r in (110, 150, 190))
    return ('<svg viewBox="0 0 720 480" role="img" aria-label="Illustration: a hand gesture becomes landmarks, '
            'passes through a neural network and becomes text">'
            f'<g fill="none" stroke="#cfc4ff" stroke-opacity=".09">{ghost}</g>'
            f'<g fill="none" stroke="#3ee6e0" stroke-width="2" stroke-opacity=".7">{flows}{out}</g>'
            f'<g class="floaty">{_hand()}</g>'
            f'<g stroke="#8b7cf6" stroke-opacity=".28">{mesh}</g><g fill="#8b7cf6">{nodes}</g>'
            f'<g class="word"><rect x="575" y="188" width="132" height="84" rx="26" fill="#cfc4ff"/>'
            f'<text x="641" y="240" text-anchor="middle" font-family="Alexandria,sans-serif" font-size="27" '
            f'font-weight="700" fill="#0a0e27">{word}</text></g>'
            f'<g fill="#8f8cb8" font-size="15" font-family="Instrument Sans,Alexandria,sans-serif">{legend}</g></svg>')


def stage_art(index: int) -> str:
    """One drawing per pipeline stage (0-4)."""
    if index == 0:  # video frames
        body = "".join(f'<rect class="word" style="animation-delay:{i * .12}s" x="{40 + i * 88}" y="{80 - i * 7}" '
                       'width="120" height="150" rx="14" fill="#191f52" stroke="#8b7cf6"/>' for i in range(5))
    elif index == 1:  # landmarks
        body = f'<g transform="translate(165,5) scale(.66)">{_hand()}</g>'
    elif index == 2:  # temporal features
        body = "".join(f'<rect class="node" style="animation-delay:{(c * 3 + r) % 9 / 4}s" x="{50 + c * 34}" y="{60 + r * 34}" '
                       f'width="26" height="26" rx="6" fill="{"#3ee6e0" if (c + r) % 4 == 0 else "#8b7cf6"}"/>'
                       for c in range(15) for r in range(5))
    elif index == 3:  # CTC: repeats and blanks collapse
        body = "".join(f'<rect x="{30 + i * 70}" y="60" width="58" height="52" rx="12" fill="#191f52" stroke="#8b7cf6"/>'
                       f'<text x="{59 + i * 70}" y="93" text-anchor="middle" fill="#f4f1ff" font-size="22">{t}</text>'
                       for i, t in enumerate(("A", "A", "–", "B", "B", "–", "C", "C")))
        body += '<path class="flow" d="M300 128 L300 175" stroke="#3ee6e0" stroke-width="3" fill="none"/>'
        body += "".join(f'<rect class="word" x="{190 + i * 80}" y="188" width="62" height="56" rx="14" fill="#f4f1ff"/>'
                        f'<text class="word" x="{221 + i * 80}" y="224" text-anchor="middle" fill="#0a0e27" font-size="24">{t}</text>'
                        for i, t in enumerate("ABC"))
    else:  # output
        body = "".join(f'<rect class="word" x="{x}" y="120" width="{w}" height="58" rx="18" fill="#8b7cf6"/>'
                       for x, w in ((70, 130), (214, 190), (418, 112)))
    return f'<svg viewBox="0 0 600 290" role="img" aria-label="Conceptual illustration of this stage">{body}</svg>'
