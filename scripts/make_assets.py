"""Generate the README figures (SVG) from a real training run.

Zero dependencies: the SVGs are hand-generated with the standard library,
so they render natively in a GitHub README and stay diff-able as text.

Usage:  python3 scripts/make_assets.py
Writes: assets/warehouse.svg, assets/policy_value.svg,
        assets/training_curve.svg
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from agent import QLearningAgent                       # noqa: E402
from warehouse_env import WarehouseEnv                 # noqa: E402
from wrappers import MonitorWrapper, PotentialShapingWrapper  # noqa: E402

# GitHub-dark palette -------------------------------------------------------
BG, PANEL, BORDER = "#0d1117", "#161b22", "#30363d"
TEXT, MUTED = "#e6edf3", "#8b949e"
GREEN, BLUE, AMBER, RED, PURPLE = "#3fb950", "#58a6ff", "#d29922", "#f85149", "#bc8cff"
FONT = "Segoe UI, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

SEED, EPISODES = 42, 3000
RANDOM_RETURN, RANDOM_SUCCESS = -135.90, 0.015   # measured, results/metrics.json


def train():
    """Same config as train.py; returns (agent, per-episode stats)."""
    env = MonitorWrapper(PotentialShapingWrapper(WarehouseEnv()))
    agent = QLearningAgent(env.observation_space_n, seed=SEED)
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=SEED + ep)
        while True:
            action = agent.act(obs)
            nxt, r, term, trunc, _ = env.step(action)
            agent.update(obs, action, r, nxt, terminated=term)
            obs = nxt
            if term or trunc:
                break
        agent.decay_epsilon()
    return agent, env.episodes


def greedy_rollout(agent):
    """Deterministic (slip=0) greedy path, for drawing on the map."""
    env = WarehouseEnv(slip=0.0)
    obs, _ = env.reset(seed=0)
    path, total = [env.START], 0.0
    while True:
        obs, r, term, trunc, info = env.step(agent.act(obs, greedy=True))
        path.append(info["pos"])
        total += r
        if term or trunc:
            return path, total, term


# Tiny SVG helpers -----------------------------------------------------------
def svg_open(w, h, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{title}">',
            f'<rect width="{w}" height="{h}" rx="12" fill="{BG}"/>']


def text(x, y, s, size=14, fill=TEXT, weight="400", anchor="start",
         family=FONT, spacing=None):
    s = str(s).replace("&", "&amp;").replace("<", "&lt;")
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{ls}>{s}</text>')


def header(parts, title, subtitle, w=900):
    parts.append(text(48, 52, title, 26, TEXT, "700"))
    parts.append(text(48, 80, subtitle, 14.5, MUTED))
    parts.append(f'<line x1="48" y1="96" x2="{w - 48}" y2="96" stroke="{BORDER}"/>')
    return parts


def lerp_color(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


def heat_color(t):
    """Dark blue -> teal -> green -> amber, t in [0, 1]."""
    stops = [(0.0, "#12233f"), (0.45, "#0f766e"), (0.75, "#3fb950"), (1.0, "#e3b341")]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            return lerp_color(c0, c1, (t - t0) / (t1 - t0))
    return stops[-1][1]


def draw_cell_base(parts, x, y, cell, r, c, fill=None):
    env = WarehouseEnv
    pos = (r, c)
    if fill is None:
        fill = "#171d27" if (r + c) % 2 == 0 else "#12161f"
    parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                 f'fill="{fill}" stroke="{BORDER}" stroke-width="1"/>')
    if pos in env.SHELVES:
        parts.append(f'<rect x="{x + 4}" y="{y + 4}" width="{cell - 8}" '
                     f'height="{cell - 8}" rx="4" fill="#5b4232"/>')
        for i in range(3):
            ly = y + cell * (0.32 + 0.18 * i)
            parts.append(f'<line x1="{x + 9}" y1="{ly:.0f}" x2="{x + cell - 9}" '
                         f'y2="{ly:.0f}" stroke="#8a6844" stroke-width="3" '
                         f'stroke-linecap="round"/>')
    if pos in env.HAZARDS:
        parts.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" '
                     f'height="{cell - 4}" rx="5" fill="none" stroke="{RED}" '
                     f'stroke-width="2" stroke-dasharray="5 4"/>')
        parts.append(text(x + cell / 2, y + cell / 2 + 7, "!", 20, RED, "800",
                          "middle"))


# Figure 1: warehouse map + greedy path --------------------------------------
def warehouse_svg(agent):
    path, total, delivered = greedy_rollout(agent)
    W, H, cell, ox, oy = 900, 600, 52, 48, 118
    p = header(svg_open(W, H, "WarehouseBot-v0 map and trained greedy path"),
               "WarehouseBot-v0 — the environment",
               "8×8 warehouse · pick up the package, deliver to the dock · "
               "10% floor slip during training")
    env = WarehouseEnv
    for r in range(8):
        for c in range(8):
            draw_cell_base(p, ox + c * cell, oy + r * cell, cell, r, c)

    def center(pos):
        return ox + pos[1] * cell + cell / 2, oy + pos[0] * cell + cell / 2

    # Greedy path
    pts = " ".join(f"{center(pos)[0]:.0f},{center(pos)[1]:.0f}" for pos in path)
    p.append(f'<polyline points="{pts}" fill="none" stroke="{PURPLE}" '
             f'stroke-width="5" stroke-linejoin="round" stroke-linecap="round" '
             f'opacity="0.9"/>')
    for i, pos in enumerate(path):
        cx, cy = center(pos)
        p.append(f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="5" fill="{BG}" '
                 f'stroke="{PURPLE}" stroke-width="3"/>')
    # Special cells (under the path markers, over the floor)
    for pos, fill, label, label_fill in [
            (env.START, BLUE, "S", "#0d1117"),
            (env.PACKAGE, AMBER, "P", "#0d1117"),
            (env.DOCK, GREEN, "D", "#0d1117")]:
        cx, cy = center(pos)
        p.append(f'<rect x="{cx - 17}" y="{cy - 17}" width="34" height="34" '
                 f'rx="8" fill="{fill}"/>')
        p.append(text(cx, cy + 7, label, 19, label_fill, "800", "middle"))

    # Legend / stats panel
    lx, lw = 516, 336
    p.append(f'<rect x="{lx}" y="{oy}" width="{lw}" height="432" rx="10" '
             f'fill="{PANEL}" stroke="{BORDER}"/>')
    p.append(text(lx + 24, oy + 40, "LEGEND", 12, MUTED, "700", spacing="2"))
    rows = [
        (BLUE, "S", "Start (0,0) — robot spawn"),
        (AMBER, "P", "Package (1,6) — pickup, +20"),
        (GREEN, "D", "Dock (7,7) — delivery, +50, terminal"),
        ("#5b4232", "≡", "Shelf — blocked, bump costs −3"),
        (RED, "!", "Spill zone — hazard, −8"),
        (PURPLE, "●", f"Trained greedy path — {len(path) - 1} steps, {total:+.0f}"),
    ]
    y = oy + 72
    for fill, glyph, label in rows:
        p.append(f'<rect x="{lx + 24}" y="{y - 16}" width="24" height="24" '
                 f'rx="6" fill="{fill}"/>')
        p.append(text(lx + 36, y + 2, glyph, 13, BG, "800", "middle"))
        p.append(text(lx + 60, y + 2, label, 13.5, TEXT))
        y += 34
    y += 2
    p.append(f'<line x1="{lx + 24}" y1="{y}" x2="{lx + lw - 24}" y2="{y}" '
             f'stroke="{BORDER}"/>')
    stats = [
        ("State space", "128 states"),
        ("Actions", "4 directions"),
        ("Step / bump / hazard", "−1 / −3 / −8"),
        ("Episode limit", "80 steps"),
        ("Slip probability", "0.10"),
    ]
    y += 30
    for k, v in stats:
        p.append(text(lx + 24, y, k, 13, MUTED))
        p.append(text(lx + lw - 24, y, v, 13, TEXT, "600", "end", MONO))
        y += 26
    p.append(text(48, H - 22,
                  "Path drawn from the trained Q-table (greedy, slip = 0). "
                  "Optimal route is 14 steps.", 12.5, MUTED))
    p.append("</svg>")
    return "\n".join(p)


# Figure 2: policy arrows + value heatmap ------------------------------------
def policy_value_svg(agent):
    W, H, cell, oy = 900, 600, 44, 142
    p = header(svg_open(W, H, "Learned value heatmap and greedy policy"),
               "What the agent learned — value & policy",
               "Cell colour = max Q(s, a) · arrow = greedy action · "
               "same colour scale in both panels")
    env = WarehouseEnv()
    values = {(r, c, hp): max(agent.q[env.encode((r, c), bool(hp))])
              for hp in (0, 1) for r in range(8) for c in range(8)
              if (r, c) not in env.SHELVES}
    vmin, vmax = min(values.values()), max(values.values())
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for hp, (ox, title, sub) in enumerate([
            (48, "Before pickup", "has_package = 0 → head for the package (P)"),
            (500, "Carrying package", "has_package = 1 → head for the dock (D)")]):
        p.append(text(ox, oy - 26, title, 17, TEXT, "700"))
        p.append(text(ox, oy - 6, sub, 12.5, MUTED))
        for r in range(8):
            for c in range(8):
                x, y = ox + c * cell, oy + r * cell
                if (r, c) in env.SHELVES:
                    draw_cell_base(p, x, y, cell, r, c)
                    continue
                target = env.PACKAGE if hp == 0 else env.DOCK
                if (r, c) == target:
                    # Unreachable state (pickup/delivery is instant), so the
                    # Q-row is untrained: draw the goal, not a fake value.
                    fill = AMBER if hp == 0 else GREEN
                    p.append(f'<rect x="{x}" y="{y}" width="{cell}" '
                             f'height="{cell}" fill="{fill}" stroke="{BG}" '
                             f'stroke-width="1.5"/>')
                    p.append(text(x + cell / 2, y + cell / 2 + 7,
                                  "P" if hp == 0 else "D", 19, BG, "800",
                                  "middle"))
                    continue
                v = values[(r, c, hp)]
                fill = heat_color((v - vmin) / (vmax - vmin))
                p.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                         f'fill="{fill}" stroke="{BG}" stroke-width="1.5"/>')
                if (r, c) in env.HAZARDS:
                    p.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" '
                             f'height="{cell - 4}" rx="4" fill="none" '
                             f'stroke="{RED}" stroke-width="2" '
                             f'stroke-dasharray="4 3"/>')
                state = env.encode((r, c), bool(hp))
                best = max(range(4), key=lambda a: agent.q[state][a])
                dr, dc = dirs[best]
                cx, cy = x + cell / 2, y + cell / 2
                x1, y1 = cx - dc * 10, cy - dr * 10
                x2, y2 = cx + dc * 10, cy + dr * 10
                # Arrowhead: two short lines at ±140° from the shaft direction
                hx, hy = dc, dr
                px, py = -hy, hx                      # perpendicular
                for s in (1, -1):
                    ex = x2 - hx * 8 + px * 5 * s
                    ey = y2 - hy * 8 + py * 5 * s
                    p.append(f'<line x1="{x2}" y1="{y2}" x2="{ex:.0f}" y2="{ey:.0f}" '
                             f'stroke="{TEXT}" stroke-width="2.4" '
                             f'stroke-linecap="round"/>')
                p.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" '
                         f'y2="{y2:.0f}" stroke="{TEXT}" stroke-width="2.4" '
                         f'stroke-linecap="round"/>')
    # Colour bar
    bx, by, bw = 48, oy + 8 * cell + 34, 804
    p.append("<defs><linearGradient id=\"heat\" x1=\"0\" x2=\"1\">"
             + "".join(f'<stop offset="{t}" stop-color="{heat_color(t)}"/>'
                       for t in (0, 0.45, 0.75, 1.0))
             + "</linearGradient></defs>")
    p.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="14" rx="7" '
             f'fill="url(#heat)"/>')
    p.append(text(bx, by + 36, f"max Q = {vmin:.1f}", 12.5, MUTED, family=MONO))
    p.append(text(bx + bw / 2, by + 36, "learned state value →", 12.5, MUTED,
                  anchor="middle"))
    p.append(text(bx + bw, by + 36, f"max Q = {vmax:.1f}", 12.5, MUTED,
                  anchor="end", family=MONO))
    p.append(text(48, H - 18,
                  "The has_package bit flips the whole policy: same cell, "
                  "different goal. That is what makes the task Markovian.",
                  12.5, MUTED))
    p.append("</svg>")
    return "\n".join(p)


# Figure 3: training curves ---------------------------------------------------
def rolling(values, window=100):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def panel(p, ox, oy, w, h, series, ymin, ymax, yticks, title, ylabel,
          baseline, baseline_label, fmt, color, marker_ep=None):
    p.append(text(ox, oy - 14, title, 16, TEXT, "700"))
    p.append(f'<rect x="{ox}" y="{oy}" width="{w}" height="{h}" rx="8" '
             f'fill="{PANEL}" stroke="{BORDER}"/>')
    def X(ep):
        return ox + 64 + (w - 84) * ep / EPISODES
    def Y(v):
        return oy + 18 + (h - 58) * (ymax - v) / (ymax - ymin)
    for tick in yticks:
        y = Y(tick)
        p.append(f'<line x1="{ox + 64}" y1="{y:.0f}" x2="{ox + w - 20}" '
                 f'y2="{y:.0f}" stroke="{BORDER}" stroke-dasharray="3 5"/>')
        p.append(text(ox + 56, y + 4, fmt(tick), 11.5, MUTED, anchor="end",
                      family=MONO))
    for ep in (0, 1000, 2000, 3000):
        p.append(text(X(ep), oy + h - 14, f"{ep:,}", 11.5, MUTED,
                      anchor="middle", family=MONO))
    p.append(text(ox + w / 2, oy + h + 24, "episode", 12.5, MUTED,
                  anchor="middle"))
    p.append(f'<text x="{ox + 16}" y="{oy + h / 2}" font-family="{FONT}" '
             f'font-size="12.5" fill="{MUTED}" text-anchor="middle" '
             f'transform="rotate(-90 {ox + 16} {oy + h / 2})">{ylabel}</text>')
    # Random baseline
    yb = Y(baseline)
    p.append(f'<line x1="{ox + 64}" y1="{yb:.0f}" x2="{ox + w - 20}" '
             f'y2="{yb:.0f}" stroke="{RED}" stroke-width="1.6" '
             f'stroke-dasharray="7 5"/>')
    p.append(text(ox + w - 24, yb - 8, baseline_label, 11.5, RED,
                  anchor="end", weight="600"))
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}"
                   for i, v in enumerate(series) if i % 10 == 0 or i == EPISODES - 1)
    p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
             f'stroke-width="2.6" stroke-linejoin="round"/>')
    if marker_ep is not None:
        mx = X(marker_ep)
        p.append(f'<line x1="{mx:.0f}" y1="{oy + 18}" x2="{mx:.0f}" '
                 f'y2="{oy + h - 40}" stroke="{MUTED}" stroke-width="1.4" '
                 f'stroke-dasharray="4 4"/>')
        p.append(text(mx + 8, oy + 34, f"100% success by ep. {marker_ep}",
                      11.5, TEXT, "600"))
    fx, fy = X(EPISODES - 1), Y(series[-1])
    p.append(f'<circle cx="{fx:.0f}" cy="{fy:.0f}" r="4.5" fill="{color}"/>')
    return p


def training_curve_svg(episodes):
    W, H = 900, 560
    p = header(svg_open(W, H, "Training curves: return and success rate"),
               "Training — 3,000 episodes, seed 42",
               "Rolling mean over the last 100 episodes · raw (unshaped) "
               "return · dashed red = random policy")
    returns = rolling([e["return"] for e in episodes])
    success = rolling([float(e["success"]) for e in episodes])
    converged = next(i for i, v in enumerate(success) if v == 1.0)
    panel(p, 48, 150, 392, 320, returns, -150, 75,
          [-150, -100, -50, 0, 50], "Episode return", "return",
          RANDOM_RETURN, f"random {RANDOM_RETURN:.0f}",
          lambda v: f"{v:.0f}", BLUE, marker_ep=converged)
    panel(p, 468, 150, 384, 320, success, 0, 1.05,
          [0, 0.25, 0.5, 0.75, 1.0], "Success rate", "success rate",
          RANDOM_SUCCESS, "random 1.5%",
          lambda v: f"{v:.0%}", GREEN, marker_ep=converged)
    p.append(text(48, 530,
                  f"Final 100 episodes: return {returns[-1]:+.1f}, "
                  f"success {success[-1]:.0%}. Greedy policy on 200 held-out "
                  f"seeds: 100% success, +52.49 return, 15.93 steps.",
                  13, TEXT, "600"))
    p.append("</svg>")
    return "\n".join(p)


def main():
    agent, episodes = train()
    out = os.path.join(ROOT, "assets")
    os.makedirs(out, exist_ok=True)
    for name, svg in [("warehouse.svg", warehouse_svg(agent)),
                      ("policy_value.svg", policy_value_svg(agent)),
                      ("training_curve.svg", training_curve_svg(episodes))]:
        path = os.path.join(out, name)
        with open(path, "w") as f:
            f.write(svg + "\n")
        print(f"wrote assets/{name} ({len(svg) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
