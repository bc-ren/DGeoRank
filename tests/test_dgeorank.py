"""Regression tests for the public inference path."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dgeorank.config import load_config, settings
from dgeorank.data import write_npz
from dgeorank.density import Distribution, NORMAL_GRID, VIEWS, matched_gaussian_grids
from dgeorank.gate import effective, trigger
from dgeorank.graph import GRAPH_VIEWS, diffuse, graph_from_neighbors, neighbors
from dgeorank.inference import fit, predict


class DGeoRankTest(unittest.TestCase):
    def test_quantile_score_matches_affine_normal_density(self):
        scale = np.array([.7, 1.2])
        means = np.array([[.2, -.5], [1.4, -.1]])
        grids = means[..., None] + scale[None, :, None] * NORMAL_GRID
        law = Distribution(grids, np.eye(2), np.eye(2), 0.)
        x = np.array([[-10., -.6], [.15, 0.], [8., -5.]])
        logp, radius = law.score(x)
        target = np.square((x[:, None] - means[None]) / scale).sum(2)
        np.testing.assert_allclose(radius, target, rtol=1e-12)
        np.testing.assert_allclose(logp, -.5 * target - np.log(2 * np.pi) - np.log(scale).sum(), rtol=1e-12)
        np.testing.assert_allclose(matched_gaussian_grids(grids), grids, atol=1e-12)

    def test_diffusion_preserves_probability(self):
        points = np.random.default_rng(7).normal(size=(20, 5)).astype(np.float32)
        graph = graph_from_neighbors(*neighbors(points, points, 5, identical=True), 5)
        base = np.column_stack((np.linspace(0, 1, len(points)), np.linspace(1, 0, len(points))))
        estimate = diffuse(graph, base, 2., np.full(len(points), .9))
        np.testing.assert_allclose(estimate.sum(1), 1., atol=2e-8, rtol=0)
        self.assertTrue((estimate >= 0).all())
        self.assertEqual((graph != graph.T).nnz, 0)

    def test_route_uses_primary_nomination_for_ties(self):
        odds = np.arange(-10, 10, dtype=float)
        self.assertEqual(effective(odds, .125, 0., 0., 0.), .125)
        seen, primary = np.array([0, 5]), np.array([5, 0])
        np.testing.assert_array_equal(trigger(np.zeros(2), 0., seen, primary)[0], [True, False])

    def test_fit_and_predict_both_protocols(self):
        rng = np.random.default_rng(17)
        views = tuple(dict.fromkeys((*VIEWS, *GRAPH_VIEWS)))
        labels = np.repeat(np.arange(3), 16)
        descriptors = rng.uniform(.1, 1., (5, 8))
        training = {key: rng.normal(size=(len(labels), 32)).astype(np.float32) for key in views}
        query = {key: rng.normal(size=(41, 32)).astype(np.float32) for key in views}
        seen, unseen = np.arange(3), np.arange(3, 5)
        config = load_config("AWA2")
        geo, atlas_options, gate = settings(config, "GZSL")
        model, atlas = fit(training, labels, descriptors, seen, unseen, atlas_options)
        full = predict(model, atlas, query, geo, atlas_options, gate, compare_readouts=True)
        np.testing.assert_array_equal(full["prediction"], np.where(full["route_seen"],
            full["seen_candidate"], full["novel_candidate"]))
        self.assertTrue(np.isfinite(full["odds"]).all())
        self.assertEqual(sum(name.startswith("readout/") for name in full), 5)
        geo, atlas_options, _ = settings(config, "CZSL")
        conventional = predict(model, atlas, query, geo, atlas_options)
        self.assertTrue(np.isin(conventional["prediction"], unseen).all())

    def test_cache_creation_is_exclusive(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "outputs.npz"
            write_npz(path, indices=np.arange(4))
            with self.assertRaises(FileExistsError):
                write_npz(path, indices=np.arange(8))
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["indices"], np.arange(4))


if __name__ == "__main__":
    unittest.main()
