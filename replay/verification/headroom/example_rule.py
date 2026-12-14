"""Example rule for score_rule.py: the constant pair (c_M, c_C) = (1/3, 1/128) on every cell.

A rule receives the 22 cell diagnostics of the default (SH) solution (study.cell_features, one row per cell) and a
read-only view of the case (score_rule.RuleView: the mesh and the viscosity; the exact solution is not available to
a rule), and returns positive multipliers of shape (cells, 2). Usage:

  python3 score_rule.py example_rule.py --groups i ii --max-n 16"""
import numpy as np

PAIR = (1 / 3, 1 / 128)


def rule(features, problem):
    return np.tile(PAIR, (len(features), 1))
