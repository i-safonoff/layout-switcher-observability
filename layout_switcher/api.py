"""Layout Switcher API; Prometheus instrumentation is student work."""

from __future__ import annotations
import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Literal

import asyncpg
from fastapi import BackgroundTasks, FastAPI, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from layout_switcher.correctors.onnx_runtime import OnnxQueryCorrector
from layout_switcher.repository import CorrectionRepository
from layout_switcher.settings import Settings


if TYPE_CHECKING:
    from layout_switcher.correctors.base import Corrector


LOGGER = logging.getLogger(__name__)


class CorrectionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=510)
    source: Literal["web", "mobile", "api"]


class CorrectionResponse(BaseModel):
    request_id: uuid.UUID
    corrected_text: str


class RejectionRequest(BaseModel):
    request_id: uuid.UUID


def create_app(  # noqa: C901 - routes and background tasks share one app lifetime
    *,
    corrector: Corrector | None = None,
    database_url: str | None = None,
    repository: CorrectionRepository | None = None,
) -> FastAPI:
    repository = repository or CorrectionRepository(database_url or Settings().database_url)
    pending_corrections: dict[uuid.UUID, asyncio.Event] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # noqa: ANN202
        await repository.connect()
        try:
            app.state.corrector = corrector or OnnxQueryCorrector.from_bundled()
            yield
        finally:
            await repository.close()

    app = FastAPI(title="Layout Switcher", lifespan=lifespan)

    async def persist_correction(
        request_id: uuid.UUID,
        source: str,
        input_text: str,
        corrected_text: str,
        inference_ms: float,
    ) -> None:
        try:
            await repository.save_correction(
                request_id=request_id,
                source=source,
                input_text=input_text,
                corrected_text=corrected_text,
                inference_ms=inference_ms,
            )
        except Exception:
            LOGGER.exception("Failed to save correction %s", request_id)
        finally:
            pending_corrections.pop(request_id).set()

    async def persist_rejection(request_id: uuid.UUID, pending: asyncio.Event | None) -> None:
        if pending is not None:
            await pending.wait()
        try:
            await repository.save_rejection(request_id)
        except Exception:
            LOGGER.exception("Failed to save rejection %s", request_id)

    @app.get("/health")
    async def health() -> dict[str, str]:
        try:
            await repository.check_connection()
        except (asyncpg.PostgresError, OSError, RuntimeError) as error:
            raise HTTPException(status_code=503, detail="Database is unavailable") from error
        return {"status": "ok"}

    @app.post("/correct", response_model=CorrectionResponse)
    async def correct(request: CorrectionRequest, background_tasks: BackgroundTasks) -> CorrectionResponse:
        started = time.perf_counter()
        corrected_text = await run_in_threadpool(app.state.corrector.process, request.text)
        inference_ms = (time.perf_counter() - started) * 1000
        request_id = uuid.uuid4()
        pending_corrections[request_id] = asyncio.Event()
        background_tasks.add_task(
            persist_correction, request_id, request.source, request.text, corrected_text, inference_ms
        )
        return CorrectionResponse(request_id=request_id, corrected_text=corrected_text)

    @app.post("/rejections", status_code=status.HTTP_204_NO_CONTENT)
    async def reject(request: RejectionRequest, background_tasks: BackgroundTasks) -> None:
        background_tasks.add_task(persist_rejection, request.request_id, pending_corrections.get(request.request_id))

    return app


app = create_app()
