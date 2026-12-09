"""Style and paths figure (6_paths) shared by analyze_tests.py (Gazebo bags) and compare_sim_paths.py
(sim_animate.py --record): the same code draws both, so the figures look the same.
Only numpy and matplotlib (no ROS): it also runs in the acados Python environment.
"""
import math
import os
from collections import defaultdict

import numpy as np

# Colours: status good / critical for the outcome (always with a marker shape too), categorical blue / orange
SUCCESS, FAILED = '#0ca30c', '#d03b3b'
BLUE, ORANGE = '#2a78d6', '#eb6834'
GRAY, INK, INK2 = '#8a8984', '#0b0b0b', '#52514e'
OUTCOME_STYLE = {'success': (SUCCESS, 'o'), 'failed': (FAILED, 'X')}
# Colour of each formulation (note of the test), the same in every figure
NOTE_COLOURS = {'leonardelli': BLUE, 'support': SUCCESS, 'robust': ORANGE, 'naive': '#8172b3'}
OTHER_COLOURS = ['#c44e9c', INK2, '#3aa6a6', '#b8860b']


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK2,
        'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 11,
        'axes.grid': True, 'grid.color': '#e6e5e1', 'grid.linewidth': 0.6, 'lines.linewidth': 1.5,
        'legend.frameon': False, 'font.size': 9})
    return plt


def save(fig, path):
    """PNG (dpi 130) and a vector PDF copy with the same name (for the thesis)."""
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    fig.savefig(os.path.splitext(path)[0] + '.pdf')
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_paths(series_list, path):
    """Paths of the robot, one panel per obstacle speed (6_paths). series_list: one dict per test with
      row   {'speed': m/s, 'outcome': 'success' | 'failed', 'note': formulation or ''}
      path  {'t', 'x', 'y'} arrays of the robot CoM
      obs   array (n, 3) of t, x, y of the obstacle (may be empty)
      goal  (x, y)
    Colour: note of the test (e.g. leonardelli / support) when the tests have one, else the outcome;
    end marker: outcome (o success, X failed); star: goal."""
    plt = _plt()
    by_speed = defaultdict(list)
    for s in series_list:
        by_speed[s['row']['speed']].append(s)
    n = len(by_speed)
    if not n:
        return
    cols = min(n, 3)
    rows_n = math.ceil(n / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(5.5 * cols, 4.2 * rows_n), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    by_note = any(s['row'].get('note') for s in series_list)
    notes = sorted({s['row'].get('note') or '(no note)' for s in series_list})
    others = iter(OTHER_COLOURS)
    note_col = {nt: NOTE_COLOURS.get(nt.lower()) or next(others, GRAY) for nt in notes}

    def colour(s):
        return note_col[s['row'].get('note') or '(no note)'] if by_note else OUTCOME_STYLE[s['row']['outcome']][0]

    for ax, speed in zip(axes.flat, sorted(by_speed)):
        for s in by_speed[speed]:
            c = colour(s)
            p = s['path']
            if s['obs'].size:
                ax.plot(s['obs'][:, 1], s['obs'][:, 2], color=c if by_note else GRAY, lw=0.8, ls='--', alpha=0.5)
                ax.plot(s['obs'][0, 1], s['obs'][0, 2], marker='o', color=GRAY, markersize=6, ls='')
            ax.plot(p['x'], p['y'], color=c, lw=1.4, alpha=0.9)
            if p['t'].size:
                ax.plot(p['x'][-1], p['y'][-1], marker=OUTCOME_STYLE[s['row']['outcome']][1], color=c,
                        markeredgecolor=INK, markersize=8, ls='', zorder=6)
            g = s.get('goal')
            if g is not None and np.all(np.isfinite(g[:2])):
                ax.plot(g[0], g[1], marker='*', color=INK, markersize=14, ls='', zorder=3)
        ax.set_title(f'obstacle {speed:.2f} m/s')
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_aspect('equal', adjustable='datalim')
    from matplotlib.lines import Line2D
    if by_note:
        handles = [Line2D([], [], color=note_col[nt], lw=1.6, label=nt) for nt in notes]
    else:
        handles = [Line2D([], [], color=SUCCESS, label='success'), Line2D([], [], color=FAILED, label='failed')]
    handles += [Line2D([], [], color=GRAY, ls='--', label='obstacle'),
                Line2D([], [], marker='o', color=INK2, ls='', label='end: success'),
                Line2D([], [], marker='X', color=INK2, ls='', label='end: failed'),
                Line2D([], [], marker='*', color=INK, ls='', markersize=12, label='goal')]
    axes.flat[0].legend(handles=handles, loc='best', fontsize=8)
    fig.suptitle('Paths of the robot\n(marker: end of the test, gray dot: obstacle at the goal command, star: goal)',
                 fontsize=9)
    save(fig, path)
