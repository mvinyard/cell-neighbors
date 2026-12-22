"""Regression tests for building a Voyager index from AnnData rows."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from anndata import AnnData

from cell_neighbors import kNN


class TestKNNBuild(unittest.TestCase):
    def test_one_serial_batch_of_contiguous_float32_vectors(self):
        vectors = np.arange(24, dtype=np.float64).reshape(4, 6)[:, ::2]
        with patch("cell_neighbors._knn.voyager.Index") as make_index:
            index = make_index.return_value
            index.add_items.return_value = list(range(len(vectors)))
            kNN(AnnData(X=vectors), use_key="X")

        index.add_item.assert_not_called()
        index.add_items.assert_called_once()
        batch = index.add_items.call_args.args[0]
        self.assertEqual(index.add_items.call_args.kwargs["num_threads"], 1)
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(batch.flags.c_contiguous)
        np.testing.assert_array_equal(batch, vectors)

    def test_empty_input_skips_native_insertion(self):
        # Calling add_items with zero rows can crash the Python process.
        with patch("cell_neighbors._knn.voyager.Index") as make_index:
            graph = kNN(AnnData(X=np.empty((0, 3))), use_key="X")
        make_index.return_value.add_items.assert_not_called()
        self.assertEqual(graph.n_obs, 0)

    def test_row_ids_and_annotations_survive_save_load(self):
        vectors = np.asfortranarray([[0, 1], [1, 1], [4, 1], [6, 1]], dtype=np.float32)
        adata = AnnData(obsm={"X_pca": vectors})
        adata.obs["label"] = ["A", "B", "C", "D"]
        graph = kNN(adata, n_neighbors=1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "knn"
            graph.save(path)
            restored = kNN.load(path, adata)

        for model in (graph, restored):
            self.assertEqual(model.n_obs, len(vectors))
            stored = model.index.get_vectors(list(range(len(vectors))))
            np.testing.assert_array_equal(stored, vectors)
            ids, distances = model.query(
                np.ascontiguousarray(vectors), include_distances=True
            )
            np.testing.assert_array_equal(ids, [[1], [0], [3], [2]])
            np.testing.assert_array_equal(distances, [[1], [1], [4], [4]])
            labels = model.count(ids, "label", max_only=True)
            self.assertEqual(labels, ["B", "A", "D", "C"])
