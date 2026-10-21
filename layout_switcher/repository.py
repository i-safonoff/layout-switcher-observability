"""Asynchronous PostgreSQL access for corrections and user feedback."""

from __future__ import annotations
from typing import TYPE_CHECKING

import asyncpg


if TYPE_CHECKING:
    import uuid


class CorrectionRepository:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self.pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        self.pool = await asyncpg.create_pool(dsn=self.dsn, min_size=1, max_size=5)

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    def _pool(self) -> asyncpg.Pool:
        if self.pool is None:
            msg = "Database pool is not initialized"
            raise RuntimeError(msg)
        return self.pool

    async def check_connection(self) -> None:
        async with self._pool().acquire() as connection:
            await connection.fetchval("SELECT 1")

    async def save_correction(
        self,
        *,
        request_id: uuid.UUID,
        source: str,
        input_text: str,
        corrected_text: str,
        inference_ms: float,
    ) -> None:
        async with self._pool().acquire() as connection:
            await connection.execute(
                """
                INSERT INTO correction_requests
                    (request_id, source, input_text, corrected_text, was_corrected, inference_ms)
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                request_id,
                source,
                input_text,
                corrected_text,
                input_text != corrected_text,
                inference_ms,
            )

    async def save_rejection(self, request_id: uuid.UUID) -> str | None:
        """Save new feedback and return its request source; duplicates return None."""
        async with self._pool().acquire() as connection:
            return await connection.fetchval(
                """
                WITH inserted AS (
                    INSERT INTO correction_rejections (request_id)
                    VALUES ($1)
                    ON CONFLICT (request_id) DO NOTHING
                    RETURNING request_id
                )
                SELECT requests.source
                FROM inserted
                JOIN correction_requests AS requests USING (request_id)
                """,
                request_id,
            )
