"""HTTP adapter for the session-local density engine; mounted before the SPA."""

from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from .volumes import VolumeDependencyError, VolumeError, VolumeStore, cube_chunks, planar_section, plane_slice


class LoadVolumeRequest(BaseModel):
    path: str | None = None
    cube_text: str | None = None
    kind: str = Field(default="unknown", max_length=80)
    label: str | None = Field(default=None, max_length=300)
    units: str = Field(default="unknown", max_length=100)


class MeshVolumeRequest(BaseModel):
    isovalue: float = Field(gt=0, allow_inf_nan=False)
    sign: Literal["positive", "negative", "both"] = "both"
    step_size: Literal[1, 2, 3, 4] = 1
    mapping_id: str | None = None


class SliceVolumeRequest(BaseModel):
    axis: Literal[0, 1, 2]
    index: int = Field(ge=0)


FiniteCoordinate = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class SectionVolumeRequest(BaseModel):
    origin_angstrom: tuple[FiniteCoordinate, FiniteCoordinate, FiniteCoordinate]
    u_angstrom: tuple[FiniteCoordinate, FiniteCoordinate, FiniteCoordinate]
    v_angstrom: tuple[FiniteCoordinate, FiniteCoordinate, FiniteCoordinate]
    width: int = Field(ge=2, le=512, strict=True)
    height: int = Field(ge=2, le=512, strict=True)

    @model_validator(mode="before")
    @classmethod
    def reject_nonfinite_json(cls, value):
        # Python's JSON reader accepts nonstandard NaN/Infinity tokens. Reject
        # them before a validation-error response echoes a nonfinite input and
        # fails strict JSON serialization itself.
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, float) and not math.isfinite(item):
                raise HTTPException(status_code=422, detail="Section coordinates and dimensions must be finite.")
            if isinstance(item, dict):
                pending.extend(item.values())
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
        return value


class OperateVolumeRequest(BaseModel):
    a_id: str
    b_id: str | None = None
    operation: Literal["add", "subtract", "multiply", "divide", "scale", "absolute", "square"]
    factor: float | None = Field(default=None, allow_inf_nan=False)


class ResampleVolumeRequest(BaseModel):
    shape: tuple[int, int, int]


def install_volume_routes(app: FastAPI, store: VolumeStore | None = None) -> VolumeStore:
    """Install on an existing app and expose the store as app.state.volumes."""
    store = store or VolumeStore()
    app.state.volumes = store

    def call(function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except VolumeDependencyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
        except VolumeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/volumes/load")
    def load_volume(request: LoadVolumeRequest):
        return call(store.load, **request.model_dump())

    @app.post("/api/volumes/operate")
    def operate_volume(request: OperateVolumeRequest):
        return call(store.operate, **request.model_dump())

    @app.get("/api/volumes/{volume_id}")
    def get_volume(volume_id: str):
        return call(store.get, volume_id).metadata()

    @app.post("/api/volumes/{volume_id}/mesh")
    def mesh_volume(volume_id: str, request: MeshVolumeRequest):
        return call(store.mesh, volume_id, **request.model_dump())

    @app.post("/api/volumes/{volume_id}/slice")
    def slice_volume(volume_id: str, request: SliceVolumeRequest):
        return call(plane_slice, call(store.get, volume_id), **request.model_dump())

    @app.post("/api/volumes/{volume_id}/section")
    def section_volume(volume_id: str, request: SectionVolumeRequest):
        return call(planar_section, call(store.get, volume_id), **request.model_dump())

    @app.post("/api/volumes/{volume_id}/resample")
    def resample_volume(volume_id: str, request: ResampleVolumeRequest):
        return call(store.resample, volume_id, request.shape)

    @app.get("/api/volumes/{volume_id}/cube")
    def download_volume(volume_id: str):
        volume = call(store.get, volume_id)
        stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", volume.label).strip("._")[:100] or "field"
        filename = stem if stem.lower().endswith((".cube", ".cub")) else stem + ".cube"
        return StreamingResponse(cube_chunks(volume), media_type="text/plain", headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    return store
