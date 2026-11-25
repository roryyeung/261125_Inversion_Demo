"""Helpers for headless smoke tests of the explore_* modules."""

import matplotlib.pyplot as plt

from gravinv.widgets_base import Explorer


def check_explorer(ex):
    """Explorer built headless; draw() runs for its first and last frame."""
    assert isinstance(ex, Explorer)
    assert ex.result is not None
    last = ex.frame.max if ex.n_frames is not None else 0
    for frame in sorted({0, last}):
        ex.draw(ex.result, frame, **ex.values)
        plt.close("all")
    ex.redraw()
    plt.close("all")
    return ex
