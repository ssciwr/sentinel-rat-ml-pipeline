"""Request schemas of the API."""

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    image_paths: list[str] = Field(min_length=1)
