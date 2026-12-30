"""HTTP endpoints for background training jobs."""

from fastapi import APIRouter, Request

from ...schemas.training import TrainingJobStatus, TrainingStartRequest

router = APIRouter(prefix="/api/training", tags=["training"])


@router.post("/start", response_model=TrainingJobStatus, status_code=202)
async def start_training(
    payload: TrainingStartRequest,
    request: Request,
) -> TrainingJobStatus:
    return request.app.state.training_service.start(payload)


@router.get("/status/{job_id}", response_model=TrainingJobStatus)
async def training_status(job_id: str, request: Request) -> TrainingJobStatus:
    return request.app.state.training_service.get(job_id)


@router.get("/jobs", response_model=list[TrainingJobStatus])
async def training_jobs(request: Request) -> list[TrainingJobStatus]:
    return request.app.state.training_service.list_jobs()


@router.post("/cancel/{job_id}", response_model=TrainingJobStatus)
async def cancel_training(job_id: str, request: Request) -> TrainingJobStatus:
    return request.app.state.training_service.cancel(job_id)
