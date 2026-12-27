# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))

project = "AGH Analytica MERCATOR"
copyright = "2026, AGH Analytica"
author = "AGH Analytica"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
autodoc_mock_imports = ["fastapi", "uvicorn", "plotly"]

templates_path = ["_templates"]
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "alabaster"
html_static_path = []


def _resolve_builtin_type_xref(app, doctree) -> None:
    """Prevent builtin ``type[...]`` annotations from colliding with ``.type`` fields."""
    from sphinx import addnodes

    for node in doctree.findall(addnodes.pending_xref):
        if (
            node.get("refdomain") == "py"
            and node.get("reftype") in ("class", "obj")
            and node.get("reftarget") == "type"
        ):
            node["reftarget"] = "builtins.type"


def setup(app) -> None:
    """Register Sphinx event hooks for clean offline documentation builds."""
    app.connect("doctree-read", _resolve_builtin_type_xref)
