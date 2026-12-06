"""Remove execution output and account metadata before committing a notebook."""

import argparse
import copy
import json
from pathlib import Path


def clean_notebook(notebook):
    """Keep sources, stable cell IDs, and notebook display settings only."""
    cleaned = copy.deepcopy(notebook)
    cleaned["metadata"] = {
        key: value
        for key, value in cleaned.get("metadata", {}).items()
        if key in {"kernelspec", "language_info"}
    }
    for cell in cleaned["cells"]:
        metadata = cell.get("metadata", {})
        cell["metadata"] = {
            key: value for key, value in metadata.items() if key in {"id", "cellView"}
        }
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return cleaned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path, help="Default: clean the input in place")
    parser.add_argument("--check", action="store_true", help="Exit 1 if cleanup is needed")
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    cleaned = clean_notebook(notebook)
    if args.check:
        if cleaned != notebook:
            parser.exit(1, "Notebook contains output or execution/account metadata.\n")
        print("Notebook is clean.")
        return
    target = args.output or args.notebook
    target.write_text(json.dumps(cleaned, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Cleaned {target.name}.")


if __name__ == "__main__":
    main()
