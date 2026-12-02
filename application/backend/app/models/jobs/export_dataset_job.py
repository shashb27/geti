# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.core.jobs.models import JobParams, JobType, ProjectJob
from app.models import DatasetFormat, DatasetItemSubset
from app.models.project import Task
from app.models.task import TaskType

VALID_FORMATS_PER_TASK = {
    TaskType.CLASSIFICATION: [DatasetFormat.GETI, DatasetFormat.VOC, DatasetFormat.YOLO, DatasetFormat.HUGGINGFACE],
    TaskType.DETECTION: [DatasetFormat.GETI, DatasetFormat.COCO, DatasetFormat.YOLO, DatasetFormat.HUGGINGFACE],
    TaskType.INSTANCE_SEGMENTATION: [
        DatasetFormat.GETI,
        DatasetFormat.COCO,
        DatasetFormat.YOLO,
        DatasetFormat.HUGGINGFACE,
    ],
}


class HFDatasetExportDestination(BaseModel):
    """Destination of a Hugging Face Hub dataset upload export.

    The Hub access token is deliberately not part of this model: it is
    resolved from the server environment by ``huggingface_hub`` (see
    ``BaseWeightsService`` for the same pattern), so that no credential is
    ever stored in job records or logs.
    """

    repo_id: str = Field(min_length=1, description="Hub repository ID in 'namespace/name' or bare 'name' form")
    private: bool = Field(True, description="Whether the created repository is private")
    create_repo: bool = Field(True, description="Whether to create the repository when it does not exist")


class ExportDatasetJobParams(JobParams):
    dataset_id: UUID | None = None
    dataset_view_id: UUID | None = None
    project_id: UUID
    task: Task
    export_format: DatasetFormat
    hf_destination: HFDatasetExportDestination | None = None
    labels: list[str] | None = None
    subsets: list[DatasetItemSubset] | None = None
    include_unannotated: bool = True

    @model_validator(mode="after")
    def validate_format(self) -> "ExportDatasetJobParams":
        """Validate that the export format is compatible with the task type."""
        if (
            self.task.task_type in VALID_FORMATS_PER_TASK
            and self.export_format not in VALID_FORMATS_PER_TASK[self.task.task_type]
        ):
            allowed = ", ".join(f.value for f in VALID_FORMATS_PER_TASK[self.task.task_type])
            raise ValueError(
                f"Export format '{self.export_format}' is not supported for {self.task.task_type} task. "
                f"Allowed formats are: {allowed}"
            )
        if (
            self.export_format is DatasetFormat.YOLO
            and self.task.task_type is TaskType.CLASSIFICATION
            and not self.task.is_multiclass
        ):
            raise ValueError(
                "Export format 'yolo' is only supported for single-label classification projects. "
                "Multi-label classification datasets cannot be represented in the YOLO classification "
                "format, which stores each image in the folder of a single class."
            )
        return self

    @model_validator(mode="after")
    def validate_dataset_id_and_view_mutually_exclusive(self) -> "ExportDatasetJobParams":
        """Validate that dataset_id and dataset_view_id are not both set."""
        if self.dataset_id is not None and self.dataset_view_id is not None:
            raise ValueError("dataset_id and dataset_view_id are mutually exclusive")
        return self

    @model_validator(mode="after")
    def validate_hf_destination(self) -> "ExportDatasetJobParams":
        """Validate that the Hugging Face destination is set iff the export format requires it."""
        if self.export_format is DatasetFormat.HUGGINGFACE and self.hf_destination is None:
            raise ValueError("Export format 'huggingface' requires the 'hf_destination' parameter")
        if self.export_format is not DatasetFormat.HUGGINGFACE and self.hf_destination is not None:
            raise ValueError("'hf_destination' is only supported for export format 'huggingface'")
        return self


class ExportDatasetJob(ProjectJob[ExportDatasetJobParams]):
    job_type: JobType = JobType.EXPORT_DATASET  # pyrefly: ignore[bad-override]
    params: ExportDatasetJobParams
