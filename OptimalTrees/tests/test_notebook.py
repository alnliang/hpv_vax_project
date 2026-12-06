"""Check the published notebook and its runtime setup without accessing study data."""

import ast
import importlib.util
import json
import os
from pathlib import Path
import types
import unittest
from unittest.mock import patch

from IPython.core.interactiveshell import InteractiveShell

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "optimal_classification_trees.ipynb"
notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def cell_source(cell):
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def license_helper():
    cell = next(c for c in notebook["cells"] if c.get("metadata", {}).get("id") == "cc09db643ea5")
    definition = next(
        item
        for item in ast.parse(cell_source(cell)).body
        if isinstance(item, ast.FunctionDef) and item.name == "configure_gurobi_license"
    )
    from tempfile import TemporaryDirectory

    module = types.ModuleType("license_setup")
    module.os = os
    module.Path = Path
    module.TemporaryDirectory = TemporaryDirectory
    module.userdata = None
    module._IN_COLAB = False
    exec(
        compile(ast.Module(body=[definition], type_ignores=[]), "license_setup", "exec"),
        module.__dict__,
    )
    return module


class NotebookTests(unittest.TestCase):
    def test_every_code_cell_parses(self):
        shell = InteractiveShell.instance()
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse(shell.input_transformer_manager.transform_cell(cell_source(cell)))

    def test_no_outputs_or_account_execution_metadata(self):
        for cell in notebook["cells"]:
            self.assertLessEqual(set(cell.get("metadata", {})), {"id", "cellView"})
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])

    def test_nbformat_schema(self):
        if importlib.util.find_spec("nbformat") is None:
            self.skipTest("Install requirements-dev.txt for nbformat validation")
        import nbformat

        nbformat.validate(nbformat.from_dict(notebook))

    def test_local_license_discovery_preserved(self):
        module = license_helper()
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(module.configure_gurobi_license())
            self.assertNotIn("GRB_LICENSE_FILE", os.environ)

    def test_explicit_license_is_not_overridden(self):
        module = license_helper()
        with patch.dict(os.environ, {"GRB_LICENSE_FILE": "/local/license.lic"}, clear=True):
            self.assertIsNone(module.configure_gurobi_license())
            self.assertEqual(os.environ["GRB_LICENSE_FILE"], "/local/license.lic")

    def test_partial_wls_credentials_fail_with_names_only(self):
        module = license_helper()
        with patch.dict(os.environ, {"WLSACCESSID": "synthetic-access-value"}, clear=True):
            with self.assertRaises(RuntimeError) as raised:
                module.configure_gurobi_license()
            self.assertIn("WLSSECRET", str(raised.exception))
            self.assertNotIn("synthetic-access-value", str(raised.exception))

    def test_runtime_wls_file_is_private_and_temporary(self):
        module = license_helper()
        values = {"WLSACCESSID": "synthetic-id", "WLSSECRET": "synthetic-value", "LICENSEID": "123"}
        with patch.dict(os.environ, values, clear=True):
            directory = module.configure_gurobi_license()
            path = Path(os.environ["GRB_LICENSE_FILE"])
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(
                path.read_text(), "".join(f"{name}={value}\n" for name, value in values.items())
            )
            directory.cleanup()
            self.assertFalse(path.exists())

    def test_rerunning_license_setup_keeps_the_active_temp_file(self):
        module = license_helper()
        values = {"WLSACCESSID": "synthetic-id", "WLSSECRET": "synthetic-value", "LICENSEID": "123"}
        with patch.dict(os.environ, values, clear=True):
            directory = module.configure_gurobi_license()
            module._license_directory = directory
            again = module.configure_gurobi_license()
            self.assertIs(again, directory)
            self.assertTrue(Path(os.environ["GRB_LICENSE_FILE"]).is_file())
            directory.cleanup()


if __name__ == "__main__":
    unittest.main()
