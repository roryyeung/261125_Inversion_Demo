"""One small helper that every interactive explorer in the notebook is built on.

An :class:`Explorer` has

* some **controls** (sliders, dropdowns, ...),
* a **compute** function that runs a calculation using the control values, and
* a **draw** function that plots the result.

If the calculation is iterative, a ▶ Play button and an iteration slider let
students step through it frame by frame (the "refreshing visualisation").
Cheap calculations re-run automatically when a control changes; expensive ones
wait for a Run button.
"""

import ipywidgets as widgets
import matplotlib.pyplot as plt
from IPython.display import clear_output, display


def slider(value, lo, hi, step, description, fmt=None, **kw):
    """A FloatSlider that only updates when released (keeps things responsive)."""
    return widgets.FloatSlider(value=value, min=lo, max=hi, step=step, description=description,
                               continuous_update=False, readout_format=fmt or ".3g",
                               style={"description_width": "initial"},
                               layout=widgets.Layout(width="320px"), **kw)


def int_slider(value, lo, hi, step, description, **kw):
    return widgets.IntSlider(value=value, min=lo, max=hi, step=step, description=description,
                             continuous_update=False, style={"description_width": "initial"},
                             layout=widgets.Layout(width="320px"), **kw)


def log_slider(value, lo_exp, hi_exp, description, step=0.1, **kw):
    """Slider whose value moves on a log10 scale (e.g. regularisation weight)."""
    return widgets.FloatLogSlider(value=value, base=10, min=lo_exp, max=hi_exp, step=step,
                                  description=description, continuous_update=False,
                                  readout_format=".2g", style={"description_width": "initial"},
                                  layout=widgets.Layout(width="320px"), **kw)


class Explorer:
    """Controls + compute + draw, with an optional Play/iteration slider.

    Parameters
    ----------
    controls : dict name -> widget. Their values are passed to compute/draw
               as keyword arguments.
    compute  : function(**values) -> result
    draw     : function(result, frame, **values); should make a matplotlib
               figure (it is shown automatically).
    n_frames : function(result) -> int, or None for a single static picture.
    auto     : True  -> recompute whenever a control changes (cheap problems)
               False -> show a Run button (expensive problems)
    start_at_end : show the final frame after computing (True) or the first.
    """

    def __init__(self, controls, compute, draw, n_frames=None, auto=True,
                 start_at_end=False, interval=300, frame_label="Iteration", run_label="Run"):
        self.controls = controls
        self.compute = compute
        self.draw = draw
        self.n_frames = n_frames
        self.start_at_end = start_at_end
        self.result = None
        self.values = {}
        self._busy = False

        self.out = widgets.Output()
        self.status = widgets.HTML()
        self.play = widgets.Play(min=0, max=0, step=1, interval=interval, description="Play")
        self.frame = widgets.IntSlider(min=0, max=0, description=frame_label,
                                       style={"description_width": "initial"},
                                       layout=widgets.Layout(width="420px"))
        widgets.link((self.play, "value"), (self.frame, "value"))
        self.frame.observe(self._on_frame, names="value")

        rows = [widgets.HBox(list(controls.values()), layout=widgets.Layout(flex_flow="row wrap"))]
        if auto:
            for w in controls.values():
                w.observe(self.run, names="value")
        else:
            button = widgets.Button(description=run_label, button_style="primary", icon="play")
            button.on_click(self.run)
            rows.append(widgets.HBox([button, self.status]))
        if n_frames is not None:
            rows.append(widgets.HBox([self.play, self.frame]))
        rows.append(self.out)
        self.ui = widgets.VBox(rows)
        self.run()

    # -- callbacks ----------------------------------------------------------
    def run(self, *_):
        self.values = {k: w.value for k, w in self.controls.items()}
        self.status.value = "<i>computing…</i>"
        self.result = self.compute(**self.values)
        self.status.value = ""
        self._busy = True                     # don't redraw while we reset the slider
        if self.n_frames is not None:
            last = max(self.n_frames(self.result) - 1, 0)
            self.frame.max = last
            self.play.max = last
            self.frame.value = last if self.start_at_end else 0
        self._busy = False
        self.redraw()

    def _on_frame(self, _change):
        if not self._busy:
            self.redraw()

    def redraw(self):
        with self.out:
            clear_output(wait=True)
            self.draw(self.result, self.frame.value, **self.values)
            plt.show()

    def _ipython_display_(self):
        display(self.ui)
