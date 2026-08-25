"""Tests for plots.py.
 
Deliberately light. The numbers going into the figures are already covered by
test_pricing.py and test_greeks.py, and asserting on visual appearance is
brittle and low value. What is worth checking is that every figure actually
gets written, is non-empty, and that the helper feeding them behaves.
"""
 
import numpy as np
import pytest
 
import plots
from plots import ALL_FIGURES, _spot_range, _evaluate, _style
from greeks import delta_call
 
 
@pytest.fixture(autouse=True)
def _apply_style():
    """Styling is applied in main(); tests call figure functions directly."""
    _style()
 
 
def test_spot_range_excludes_zero():
    """log(S/K) is undefined at S=0, so the range must stay strictly positive."""
    spots = _spot_range()
    assert spots.min() > 0
    assert len(spots) > 1
 
 
def test_evaluate_matches_direct_call():
    """The helper is a plain loop, so it must agree with calling the function."""
    spots = _spot_range(90, 110, 5)
    values = _evaluate(delta_call, spots)
    assert len(values) == len(spots)
    for S, v in zip(spots, values):
        assert v == pytest.approx(delta_call(S, plots.K, plots.T,
                                             plots.R, plots.SIGMA))
 
 
@pytest.mark.parametrize("figure_func", ALL_FIGURES,
                         ids=[f.__name__ for f in ALL_FIGURES])
def test_figure_is_written(figure_func, tmp_path, monkeypatch):
    """Every figure function writes a non-trivial PNG.
 
    Redirects output to a temporary directory so running the tests does not
    overwrite the committed figures.
    """
    monkeypatch.setattr(plots, "FIGURES", tmp_path)
 
    path = figure_func()
 
    assert path.exists()
    assert path.suffix == ".png"
    # A blank PNG is only a few hundred bytes; a real plot is far larger.
    assert path.stat().st_size > 10_000
 
 
def test_all_figures_have_distinct_names(tmp_path, monkeypatch):
    """No figure silently overwrites another."""
    monkeypatch.setattr(plots, "FIGURES", tmp_path)
    paths = [func() for func in ALL_FIGURES]
    assert len(set(paths)) == len(ALL_FIGURES)