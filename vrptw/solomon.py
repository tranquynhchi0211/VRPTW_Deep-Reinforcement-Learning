"""Parser for Solomon benchmark files (C101.txt, R101.txt, ...).

Native values are preserved. `n_customers` keeps the first n customers
(the usual 25/50/100 convention).
"""
from __future__ import annotations

import numpy as np


def load_solomon(path, n_customers=None):
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    capacity, rows = None, []
    for i, ln in enumerate(lines):
        parts = ln.split()
        if parts[0].upper() == "NUMBER" and i + 1 < len(lines):
            capacity = float(lines[i + 1].split()[1])
        if len(parts) == 7:
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                pass
    if capacity is None or not rows:
        raise ValueError(f"{path}: not a Solomon-format file")
    data = np.asarray(rows)
    if n_customers is not None:
        data = data[: n_customers + 1]
    return dict(
        coords=data[None, :, 1:3].copy(),
        demand=data[None, :, 3].copy(),
        ready=data[None, :, 4].copy(),
        due=data[None, :, 5].copy(),
        service=data[None, :, 6].copy(),
        capacity=np.array([capacity]),
        horizon=np.array([data[0, 5]]),
        name=lines[0],
    )
