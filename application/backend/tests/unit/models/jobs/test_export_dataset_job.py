# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.models import DatasetFormat, ExportDatasetJobParams, HFDatasetExportDestination, Task, TaskType


class TestExportDatasetJobParams:
    @pytest.mark.parametrize(
        ("task_type", "export_format"),
        [
            (TaskType.CLASSIFICATION, DatasetFormat.GETI),
            (TaskType.CLASSIFICATION, DatasetFormat.VOC),
            (TaskType.DETECTION, DatasetFormat.GETI),
            (TaskType.DETECTION, DatasetFormat.COCO),
            (TaskType.DETECTION, DatasetFormat.YOLO),
            (TaskType.INSTANCE_SEGMENTATION, DatasetFormat.GETI),
            (TaskType.INSTANCE_SEGMENTATION, DatasetFormat.COCO),
            (TaskType.INSTANCE_SEGMENTATION, DatasetFormat.YOLO),
        ],
    )
    def test_validate_format_valid(self, task_type: TaskType, export_format: DatasetFormat):
        """Test that valid combinations of task and export format are accepted."""
        try:
            ExportDatasetJobParams(
                project_id=uuid4(),
                task=Task(task_type=task_type),
                export_format=export_format,
            )
        except ValidationError:
            pytest.fail("Validation failed for a valid combination.")

    def test_validate_format_yolo_valid_for_multiclass_classification(self):
        """Test that the YOLO format is accepted for single-label classification."""
        params = ExportDatasetJobParams(
            project_id=uuid4(),
            task=Task(task_type=TaskType.CLASSIFICATION, exclusive_labels=True),
            export_format=DatasetFormat.YOLO,
        )
        assert params.export_format is DatasetFormat.YOLO

    def test_validate_format_yolo_invalid_for_multilabel_classification(self):
        """Test that the YOLO format is rejected for multi-label classification."""
        with pytest.raises(ValidationError, match="Export format 'yolo' is only supported for single-label"):
            ExportDatasetJobParams(
                project_id=uuid4(),
                task=Task(task_type=TaskType.CLASSIFICATION, exclusive_labels=False),
                export_format=DatasetFormat.YOLO,
            )

    @pytest.mark.parametrize(
        ("task_type", "export_format"),
        [
            (TaskType.CLASSIFICATION, DatasetFormat.COCO),
            (TaskType.DETECTION, DatasetFormat.VOC),
            (TaskType.INSTANCE_SEGMENTATION, DatasetFormat.VOC),
        ],
    )
    def test_validate_format_invalid(self, task_type: TaskType, export_format: DatasetFormat):
        """Test that invalid combinations of task and export format raise a ValueError."""
        with pytest.raises(
            ValidationError, match=f"Export format '{export_format}' is not supported for {task_type} task."
        ):
            ExportDatasetJobParams(
                project_id=uuid4(),
                task=Task(task_type=task_type),
                export_format=export_format,
            )

    def test_dataset_id_and_dataset_view_id_mutually_exclusive(self):
        """Test that setting both dataset_id and dataset_view_id raises a ValueError."""
        with pytest.raises(ValidationError, match="dataset_id and dataset_view_id are mutually exclusive"):
            ExportDatasetJobParams(
                project_id=uuid4(),
                task=Task(task_type=TaskType.DETECTION),
                export_format=DatasetFormat.COCO,
                dataset_id=uuid4(),
                dataset_view_id=uuid4(),
            )

    def test_dataset_view_id_alone_is_valid(self):
        """Test that dataset_view_id can be set without dataset_id."""
        params = ExportDatasetJobParams(
            project_id=uuid4(),
            task=Task(task_type=TaskType.DETECTION),
            export_format=DatasetFormat.COCO,
            dataset_view_id=uuid4(),
        )
        assert params.dataset_id is None
        assert params.dataset_view_id is not None


class TestExportDatasetJobParamsHuggingFace:
    @pytest.mark.parametrize(
        "task_type",
        [TaskType.CLASSIFICATION, TaskType.DETECTION, TaskType.INSTANCE_SEGMENTATION],
    )
    def test_huggingface_format_valid_for_all_task_types(self, task_type: TaskType):
        """Hugging Face upload is available for every task type that supports export."""
        params = ExportDatasetJobParams(
            project_id=uuid4(),
            task=Task(task_type=task_type),
            export_format=DatasetFormat.HUGGINGFACE,
            hf_destination=HFDatasetExportDestination(repo_id="user/my-dataset"),
        )
        assert params.hf_destination is not None
        assert params.hf_destination.repo_id == "user/my-dataset"

    def test_huggingface_format_requires_hf_destination(self):
        """Export format 'huggingface' without a destination is rejected."""
        with pytest.raises(ValidationError, match="Export format 'huggingface' requires the 'hf_destination'"):
            ExportDatasetJobParams(
                project_id=uuid4(),
                task=Task(task_type=TaskType.DETECTION),
                export_format=DatasetFormat.HUGGINGFACE,
            )

    def test_hf_destination_rejected_for_other_formats(self):
        """A Hugging Face destination is rejected for disk formats."""
        with pytest.raises(ValidationError, match="'hf_destination' is only supported for export format"):
            ExportDatasetJobParams(
                project_id=uuid4(),
                task=Task(task_type=TaskType.DETECTION),
                export_format=DatasetFormat.COCO,
                hf_destination=HFDatasetExportDestination(repo_id="user/my-dataset"),
            )

    def test_hf_destination_defaults(self):
        """Repositories are created private by default and created when missing."""
        destination = HFDatasetExportDestination(repo_id="user/my-dataset")
        assert destination.private is True
        assert destination.create_repo is True

    def test_hf_destination_requires_non_empty_repo_id(self):
        """An empty repository ID is rejected."""
        with pytest.raises(ValidationError, match="repo_id"):
            HFDatasetExportDestination(repo_id="")
