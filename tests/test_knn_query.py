"""Regression tests for self-exclusion in reference and external queries."""

import unittest

import numpy as np
from anndata import AnnData

from cell_neighbors import kNN


class TestKNNQuery(unittest.TestCase):
    def setUp(self):
        self.ref = AnnData(X=np.array([[0], [2], [9]], dtype=np.float32))
        self.ref.obs["label"] = ["A", "B", "C"]
        self.graph = kNN(self.ref, use_key="X", n_neighbors=1)
        self.external = np.array([[0.25]], dtype=np.float32)

    def test_external_query_keeps_closest_match(self):
        ids, distances = self.graph.query(
            self.external, include_distances=True, exclude_self=False
        )
        np.testing.assert_array_equal(ids, [[0]])
        np.testing.assert_array_equal(distances, [[0.0625]])

    def test_external_query_can_request_every_reference_row(self):
        ids, distances = self.graph.query(self.ref.X[:1], 3, True, exclude_self=False)
        np.testing.assert_array_equal(ids, [[0, 1, 2]])
        np.testing.assert_array_equal(distances, [[0, 4, 81]])

    def test_noncontiguous_queries_use_the_correct_coordinates(self):
        ref = AnnData(X=np.array([[0, 0], [0, 9], [9, 0]], dtype=np.float32))
        graph = kNN(ref, use_key="X", n_neighbors=1)
        points = np.asfortranarray([[0, 0], [9, 0]], dtype=np.float32)
        np.testing.assert_array_equal(graph.query(points, exclude_self=False), [[0], [2]])

    def test_existing_positional_calls_still_skip_the_first_match(self):
        ids, distances = self.graph.query(self.ref.X[:1], 2, True)
        np.testing.assert_array_equal(ids, [[1, 2]])
        np.testing.assert_array_equal(distances, [[4, 81]])
        np.testing.assert_array_equal(self.graph.query(self.external), [[1]])

    def test_duplicate_embeddings_exclude_only_the_given_row(self):
        ref = AnnData(X=np.array([[0], [0], [9]], dtype=np.float32))
        graph = kNN(ref, use_key="X", n_neighbors=1)
        ids, distances = graph.query(
            ref.X[[1, 0]], query_ids=[1, 0], include_distances=True
        )
        np.testing.assert_array_equal(ids, [[0], [1]])
        np.testing.assert_array_equal(distances, [[0], [0]])

    def test_self_can_be_missing_or_rank_second(self):
        ref = AnnData(X=np.array([[1], [2], [3], [4]], dtype=np.float32))
        graph = kNN(ref, use_key="X", n_neighbors=2, metric="inner_product")
        ids, distances = graph.query(
            ref.X[[0, 2]], query_ids=[0, 2], include_distances=True
        )
        np.testing.assert_array_equal(ids, [[3, 2], [3, 1]])
        np.testing.assert_array_equal(distances, [[-3, -2], [-11, -5]])

    def test_external_aggregation_uses_requested_neighbors(self):
        counts = self.graph.aggregate(
            self.external, "label", n_neighbors=2, exclude_self=False
        )
        self.assertEqual(counts.to_dict("records"), [{"A": 1, "B": 1}])
        sets = np.array([[[0.25]], [[8.75]]], dtype=np.float32)
        labels = self.graph.multi_aggregate(
            sets, "label", max_only=True, exclude_self=False
        )
        self.assertEqual(labels.values.tolist(), [["A", "C"]])

    def test_multi_aggregate_accepts_shared_or_per_set_reference_ids(self):
        ref = AnnData(X=np.array([[0], [0], [9]], dtype=np.float32))
        ref.obs["label"] = ["A", "B", "C"]
        graph = kNN(ref, use_key="X", n_neighbors=1)
        sets = np.stack([ref.X[:2], ref.X[:2]])
        shared = graph.multi_aggregate(sets, "label", query_ids=[0, 1])
        for frame in shared:
            self.assertEqual(frame.values.tolist(), [[0, 1], [1, 0]])
        labels = graph.multi_aggregate(
            sets, "label", max_only=True, query_ids=[[0, 1], [1, 0]]
        )
        self.assertEqual(labels.values.tolist(), [["B", "A"], ["A", "B"]])

    def test_invalid_exclusions_fail_clearly(self):
        for bad_ids in ([0, 1], [[0]], [-1], [3], [0.5], [True]):
            with self.subTest(ids=bad_ids), self.assertRaisesRegex(
                ValueError, "query_ids"
            ):
                self.graph.query(self.external, query_ids=bad_ids)
        with self.assertRaisesRegex(ValueError, "exclude_self"):
            self.graph.query(self.external, exclude_self="False")
        with self.assertRaisesRegex(ValueError, "query_ids"):
            self.graph.query(self.external, exclude_self=False, query_ids=[0])
        with self.assertRaisesRegex(ValueError, "query_ids"):
            self.graph.multi_aggregate(self.ref.X[None], "label", query_ids=[[0], [1]])
        with self.assertRaisesRegex(ValueError, "n_neighbors"):
            self.graph.query(self.ref.X, n_neighbors=self.graph.n_obs)

    def test_neighbor_count_must_be_valid_for_the_selected_mode(self):
        for k in (0, -1, 1.5, self.graph.n_obs + 1):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "n_neighbors"):
                self.graph.query(self.external, n_neighbors=k, exclude_self=False)
        single = kNN(self.ref[:1].copy(), use_key="X", n_neighbors=1)
        ids = single.query(self.external, exclude_self=False)
        np.testing.assert_array_equal(ids, [[0]])
        with self.assertRaisesRegex(ValueError, "at least 2"):
            single.query(self.external)

    def test_mixed_booleans_are_not_coerced_to_row_positions(self):
        with self.assertRaisesRegex(ValueError, "query_ids"):
            self.graph.query(self.ref.X[:2], query_ids=[0, True])
        with self.assertRaisesRegex(ValueError, "query_ids"):
            self.graph.multi_aggregate(
                self.ref.X[None, :2], "label", query_ids=[[0, np.bool_(True)]]
            )
