# cell-neighbors

Neighbor graphs for single-cell data (`AnnData`)

This repository provides a Python package for building k-nearest neighbor (`kNN`) graphs from `AnnData` objects.

The package is built on the `Voyager` library from Spotify.

## Features
- Efficient kNN Graph Construction from `Voyager`.
- Direct `AnnData` integration
- Flexible querying of neighbors in the constructed `kNN` graph index.

## Installation

Install the latest release from PyPI:

```bash
pip install cell-neighbors
```

or, if you use `uv`:

```bash
uv pip install cell-neighbors
# or, to add it to your pyproject.toml
uv add cell-neighbors
```

## Querying neighbors

Use `exclude_self=False` for simulated or held-out cells. This keeps the
closest reference cell, even if its coordinates match the query exactly.

```python
import numpy as np
from anndata import AnnData
from cell_neighbors import kNN

ref = AnnData(X=np.array([[0.0], [2.0], [9.0]], dtype=np.float32))
ref.obs["cell_type"] = ["A", "B", "C"]
graph = kNN(ref, use_key="X", n_neighbors=1)

external = np.array([[0.25]], dtype=np.float32)
ids = graph.query(external, exclude_self=False)  # [[0]]
counts = graph.aggregate(external, "cell_type", exclude_self=False)  # A gets one vote

# For reference cells, pass their zero-based row positions in query order.
rows = [1, 0]
ids = graph.query(ref.X[rows], query_ids=rows)  # [[0], [1]]
```

By default, `exclude_self=True` keeps the behavior of previous releases and
skips the first match. Pass `query_ids` to exclude only the specified reference
row for each query. This preserves distinct cells with identical coordinates.
Use row positions in the original index, even when querying a reordered subset.

`query()`, `aggregate()`, and `multi_aggregate()` all accept these options.
For multiple sets, pass one shared vector of IDs or a matrix with one row
per set. Omit `query_ids` when using `exclude_self=False`. External queries
can request all reference rows. Self-exclusion requires one extra candidate.
Voyager uses approximate search and can raise `RecallError` if it finds too
few candidates, particularly when many reference cells have identical coordinates.
