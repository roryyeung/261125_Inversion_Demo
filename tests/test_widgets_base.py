"""Headless tests for gravinv.widgets_base.Explorer."""

import matplotlib.pyplot as plt
import pytest

from gravinv.widgets_base import Explorer, int_slider, log_slider, slider


@pytest.fixture
def counting_explorer():
    calls = {"compute": 0, "draw": 0}

    def compute(a, n):
        calls["compute"] += 1
        return list(range(n))

    def draw(result, frame, a, n):
        calls["draw"] += 1
        fig, ax = plt.subplots()
        ax.plot(result[: frame + 1])
        plt.close(fig)

    ex = Explorer({"a": slider(1.0, 0.0, 2.0, 0.1, "a"), "n": int_slider(5, 1, 20, 1, "n")},
                  compute, draw, n_frames=len, auto=True)
    return ex, calls


def test_explorer_computes_once_on_construction(counting_explorer):
    ex, calls = counting_explorer
    assert calls["compute"] == 1
    assert calls["draw"] >= 1
    assert ex.result == [0, 1, 2, 3, 4]
    assert ex.frame.max == 4 and ex.play.max == 4
    assert ex.values == {"a": 1.0, "n": 5}


def test_changing_control_recomputes(counting_explorer):
    ex, calls = counting_explorer
    ex.controls["n"].value = 8
    assert calls["compute"] == 2
    assert ex.frame.max == 7


def test_frame_change_redraws_without_recompute(counting_explorer):
    ex, calls = counting_explorer
    before = dict(calls)
    ex.frame.value = 3
    assert calls["compute"] == before["compute"]
    assert calls["draw"] == before["draw"] + 1
    ex.redraw()


def test_play_is_linked_to_frame(counting_explorer):
    ex, _ = counting_explorer
    ex.play.value = 2
    assert ex.frame.value == 2


def test_run_button_mode_and_static_mode():
    calls = []
    ex = Explorer({"x": log_slider(1e-3, -6, 0, "x")}, lambda x: calls.append(x) or x,
                  lambda r, f, x: None, n_frames=None, auto=False)
    assert len(calls) == 1
    ex.controls["x"].value = 1e-2          # auto=False: no recompute until Run
    assert len(calls) == 1
    ex.run()
    assert len(calls) == 2
