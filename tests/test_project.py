"""Structural regressions: no weights, downloads, or paid APIs."""
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from modality_gap.models import KINDS, MODELS, select_models


class ProjectTests(unittest.TestCase):
    def test_archived_models_cannot_be_selected(self):
        self.assertEqual(set(MODELS), {"qwen3_vl_embedding_2b", "embeddinggemma_2"})
        self.assertEqual(set(KINDS), {"qwen3vl", "embeddinggemma"})
        with self.assertRaises(SystemExit):
            select_models(["gme_2b"])

    def test_cli_selects_dataset_before_loading_stage(self):
        from modality_gap.__main__ import main
        with patch.object(sys, "argv", ["modality-gap", "followup", "embeddinggemma_2", "--dataset", "flickr", "--smoke"]), patch.dict(os.environ), patch("runpy.run_module") as run:
            main()
            self.assertEqual(os.environ["GAP_DATA"], "flickr")
            self.assertEqual(sys.argv[1:], ["embeddinggemma_2", "--smoke"])
            run.assert_called_once_with("modality_gap.followup", run_name="__main__")

    def test_help_does_not_import_model_runtime(self):
        code = "import sys; from modality_gap.__main__ import main; sys.argv=['modality-gap']; main(); assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("analyze-followup", result.stdout)

    def test_report_ignores_models_outside_scope(self):
        # Old mixed-model analysis files must not leak excluded models into the report.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"results").mkdir()
            (root/"results/followup_analysis.json").write_text(json.dumps({
                "gme_2b": {"base_gap_norm": .4, "rows": {}, "paired_wording": {}}}))
            from modality_gap import report
            with patch.object(report, "ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                report.main()
            self.assertNotIn("gme_2b", (root/"reports/RESULTS.txt").read_text())

    def test_gap_plane_places_centroids_in_gap_units(self):
        from modality_gap.geometry import gap_plane, joint_pca
        rng = np.random.default_rng(1)
        I = rng.normal(size=(30, 8)) + 1.0
        T = rng.normal(size=(60, 8))
        g = I.mean(0) - T.mean(0)
        conds = {"base": T, "halfway": T + .5 * g, "ortho": T + np.eye(8)[0] - (np.eye(8)[0] @ g) / (g @ g) * g}
        out = gap_plane(I, T, conds, {"base": "base", "halfway": "a", "ortho": "b"})
        self.assertAlmostEqual(out["points"]["halfway"]["x"], .5)
        self.assertAlmostEqual(out["points"]["ortho"]["x"], 0.0)
        self.assertEqual(len(joint_pca(I, T)["scores"]), 90)

    def test_dataset_paths_are_root_relative_and_overridable(self):
        code = "from modality_gap.common import ROOT,DATA,RES; from pathlib import Path; assert ROOT==Path('/tmp/modality-gap-test').resolve(); assert DATA==ROOT/'data/flickr'; assert RES==ROOT/'results/flickr'"
        env = dict(os.environ, MODALITY_GAP_ROOT="/tmp/modality-gap-test", GAP_DATA="flickr")
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class PaperAnalysisTests(unittest.TestCase):
    """Synthetic checks of the paper analyses; no cached embeddings needed."""

    def setUp(self):
        from modality_gap import paper_analysis as pa
        self.pa = pa
        rng = np.random.default_rng(0)
        self.labels = np.repeat(np.arange(20), 5)
        self.I = pa.l2(rng.normal(size=(20, 16)) + 2.0)
        self.T = pa.l2(self.I[self.labels] + rng.normal(scale=.8, size=(100, 16)) - 1.0)
        self.boot = pa.boot_indices(20, n_boot=200)

    def test_gap_shift_equals_image_prior_for_text_to_image(self):
        pa = self.pa
        g = self.I.mean(0) - self.T.mean(0)
        for alpha in (-1, .5, 2):
            direct = pa.caption_hits(self.I, pa.l2(self.T + alpha * g), self.labels).mean()
            prior = ((self.T @ self.I.T + alpha * (self.I @ g)).argmax(1) == self.labels).mean()
            self.assertEqual(direct, prior)
        diag = pa.gap_diagnostics(self.I, self.T, self.labels)
        self.assertAlmostEqual(diag["R1_t2i_by_alpha_prior_form"]["0"], pa.caption_hits(self.I, self.T, self.labels).mean())

    def test_centering_fully_absorbs_a_constant_text_shift(self):
        pa = self.pa
        shifted = self.T + 3 * (self.I.mean(0) - self.T.mean(0))   # unnormalized: centering removes it exactly
        out = pa.centering_absorption(self.I, self.T, {"shift": (self.I, shifted)}, self.labels, self.boot)
        row = out["rows"]["shift"]
        self.assertAlmostEqual(row["gain_centered"], 0.0)
        self.assertEqual(row["gain_centered_ci95"], [0.0, 0.0])

    def test_paired_delta_ci_brackets_mean_and_is_deterministic(self):
        pa = self.pa
        a = pa.caption_hits(self.I, self.T, self.labels)
        b = np.zeros_like(a)
        m, ci, _ = pa.delta(a, b, self.labels, self.boot)
        self.assertLessEqual(ci[0], m)
        self.assertGreaterEqual(ci[1], m)
        self.assertEqual(ci, pa.delta(a, b, self.labels, pa.boot_indices(20, n_boot=200))[1])

    def test_sweep_regression_partial_correlation_controls_for_dcos(self):
        rows = {f"c{i}": {"projected_gap_closed": x, "d_matched_cos": x, "dR1": 2 * x + .01 * (-1) ** i}
                for i, x in enumerate(np.linspace(-.3, .6, 10))}
        reg = self.pa.sweep_regression(rows)
        self.assertGreater(reg["spearman_closed_vs_dR1"][0], .9)
        self.assertEqual(reg["n_conditions"], 10)


if __name__ == "__main__":
    unittest.main()
