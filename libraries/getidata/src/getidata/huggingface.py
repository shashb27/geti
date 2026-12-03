# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Upload a getidata dataset to a Hugging Face Hub dataset repository.

Hugging Face is an upload *destination*, not a disk format: it does not fit
the ``DataFormat`` registry used for load/save on the local filesystem.
Instead, this module provides an upload sink that reuses the native getidata
exporter and transfers the result to a Hub dataset repository with
``huggingface_hub``.

The uploaded repository contains the native getidata layout, which is the
only layout that round-trips losslessly back into Geti:

- ``data.parquet``: the dataset DataFrame (portable, relative media paths)
- ``metadata.json``: schema, categories and video metadata
- ``images/`` (and ``videos/``): the exported media files
- ``README.md``: a generated dataset card describing the layout

``huggingface_hub`` is an optional dependency: it is imported lazily and a
helpful ``ImportError`` is raised when it is missing, mirroring the pattern
of ``model_api.utils.hf_hub_helper``. Install it with the ``huggingface``
extra: ``pip install 'getidata[huggingface]'``.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from .export_import import VERSION, ExportMode, export_dataset

if TYPE_CHECKING:
    from .dataset import Dataset, DType

_HF_IMPORT_ERROR = (
    "Uploading datasets to the Hugging Face Hub requires the 'huggingface_hub' package. "
    "Install it with: pip install 'getidata[huggingface]'"
)

# Repository IDs are `namespace/name` (or a bare name, which the Hub resolves
# to the authenticated user's namespace). This mirrors the identifier rules
# documented by huggingface_hub, kept deliberately strict.
_REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$")

DEFAULT_ENDPOINT = "https://huggingface.co"


def validate_hf_repo_id(repo_id: str) -> None:
    """
    Validate a Hugging Face repository ID.

    Args:
        repo_id: Repository ID in ``namespace/name`` (or bare ``name``) form.

    Raises:
        ValueError: If the repository ID is not a valid Hub identifier.
    """
    if not isinstance(repo_id, str) or not _REPO_ID_PATTERN.match(repo_id):
        raise ValueError(
            f"Invalid Hugging Face repository ID: {repo_id!r}. "
            "Expected a repository name or 'namespace/name' using letters, digits, '_', '-' and '.'."
        )


def _subset_split_counts(dataset: Dataset[DType]) -> list[dict[str, Any]]:
    """Count the samples per subset, for the dataset card's `splits` section."""
    from .fields.datasets import SubsetField

    splits: list[dict[str, Any]] = []
    for attr_name, attr_info in dataset.schema.attributes.items():
        if not isinstance(attr_info.field, SubsetField) or attr_name not in dataset.df.columns:
            continue
        value_counts = dataset.df[attr_name].value_counts()
        for row in value_counts.sort(attr_name).iter_rows(named=True):
            splits.append({"name": str(row[attr_name]), "num_examples": int(row["count"])})
    return splits


def _label_names(dataset: Dataset[DType]) -> list[str]:
    """Collect the label names of all attributes that carry label categories."""
    from .categories import LabelCategories

    labels: list[str] = []
    for attr_name in dataset.schema.attributes:
        categories = dataset.schema.get_categories_for_field(attr_name)
        if isinstance(categories, LabelCategories):
            labels.extend(label for label in categories.labels if label not in labels)
    return labels


def generate_dataset_card(
    dataset: Dataset[DType],
    repo_id: str,
    *,
    license: str | None = None,
) -> str:
    """
    Generate a Hugging Face dataset card (README.md) for a getidata dataset.

    The card carries YAML front matter with the split sizes and tags that the
    Hub can use for indexing, followed by a body documenting the repository
    layout and how to load the data or re-import it into Geti.

    Args:
        dataset: The dataset that will be uploaded.
        repo_id: The destination Hub repository ID.
        license: Optional license identifier (e.g. ``"apache-2.0"``) for the
            front matter. When omitted, no ``license`` key is written and the
            card consumer must decide.

    Returns:
        The full README.md content, ready to be written to the repository.
    """
    front_matter: dict[str, Any] = {
        "tags": ["geti"],
        "dataset_info": {
            "splits": _subset_split_counts(dataset),
            "num_examples": len(dataset),
        },
    }
    if license is not None:
        front_matter["license"] = license

    labels = _label_names(dataset)
    features = sorted(dataset.schema.attributes.keys())

    lines = [
        "---",
        yaml.safe_dump(front_matter, sort_keys=True).rstrip("\n"),
        "---",
        "",
        f"# {repo_id}",
        "",
        "This dataset was exported from [Intel Geti](https://docs.geti.intel.com) in the "
        f"native getidata layout (getidata {VERSION}).",
        "",
        "## Repository layout",
        "",
        "- `data.parquet` - the dataset table; media paths are relative to the repository root",
        "- `metadata.json` - schema and category (label) definitions",
        "- `images/`, `videos/` - the media files referenced by the table",
        "",
        "## Usage",
        "",
        "Load the table with any Parquet reader (e.g. polars, pyarrow) or the `load_dataset` builder:",
        "",
        "```python",
        "import polars as pl",
        'df = pl.read_parquet("hf://datasets/' + repo_id + '/data.parquet")',
        "```",
        "",
    ]
    if labels:
        lines += [
            "## Labels",
            "",
            ", ".join(f"`{label}`" for label in labels),
            "",
        ]
    if features:
        lines += [
            "## Features",
            "",
            ", ".join(f"`{name}`" for name in features),
            "",
        ]
    lines += [
        "## Re-import into Geti",
        "",
        'Download the repository (e.g. `huggingface_hub.snapshot_download(..., repo_type="dataset")`) '
        "and import the folder with `getidata.import_dataset` or the Geti application's "
        "dataset import dialog.",
        "",
    ]
    return "\n".join(lines)


def upload_dataset_to_huggingface(  # noqa: PLR0913 - destination options map 1:1 to Hub call parameters
    dataset: Dataset[DType],
    repo_id: str,
    *,
    token: str | None = None,
    endpoint: str | None = None,
    private: bool = True,
    create_repo: bool = True,
    revision: str = "main",
    license: str | None = None,
) -> str:
    """
    Export *dataset* and upload it to a Hugging Face Hub dataset repository.

    The dataset is first exported in the native getidata layout (see
    :func:`getidata.export_import.export_dataset`) to a temporary directory,
    together with a generated ``README.md`` dataset card, and then uploaded
    with ``HfApi.upload_folder``.

    Args:
        dataset: The dataset to upload.
        repo_id: Destination repository ID, ``namespace/name`` or a bare name
            (resolved against the token owner's namespace by the Hub).
        token: Hugging Face access token. When ``None``, ``huggingface_hub``
            resolves the token itself (``HF_TOKEN`` environment variable or
            the local ``hf auth`` cache). Geti intentionally never passes a
            token through its own API or stores it in job records.
        endpoint: Hugging Face Hub endpoint; defaults to the public Hub
            (``https://huggingface.co``). Point this at a Hub-compatible
            enterprise endpoint when needed.
        private: Whether to create the repository as private. Ignored when
            the repository already exists or *create_repo* is ``False``.
        create_repo: Whether to create the repository when it does not exist.
            When ``False``, the upload fails if the repository is missing.
        revision: The branch/revision to upload to.
        license: Optional license identifier written to the dataset card.

    Returns:
        The URL of the uploaded dataset repository.

    Raises:
        ImportError: If ``huggingface_hub`` is not installed.
        ValueError: If *repo_id* is not a valid Hub repository ID.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise ImportError(_HF_IMPORT_ERROR) from error

    validate_hf_repo_id(repo_id)

    with tempfile.TemporaryDirectory() as temp_dir:
        # export_dataset requires the output directory to not exist yet
        export_dir = Path(temp_dir) / "dataset"
        export_dataset(dataset=dataset, output_path=export_dir, export_media=ExportMode.COPY)
        card_path = export_dir / "README.md"
        card_path.write_text(generate_dataset_card(dataset, repo_id, license=license), encoding="utf-8")

        api = HfApi(token=token, endpoint=endpoint)
        if create_repo:
            api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        # delete_patterns makes the repository an exact mirror of this export:
        # upload_folder alone only adds and updates files, so a re-export with
        # fewer samples would leave the removed media behind. Files a user
        # added to the repository by hand are also removed - the repository is
        # treated as export-owned.
        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=export_dir,
            revision=revision,
            delete_patterns=["**"],
        )

    return f"{api.endpoint.rstrip('/')}/datasets/{repo_id}"
