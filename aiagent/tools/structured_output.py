def OpenAI(*args, **kwargs):
    """Lazy OpenAI client: keeps the SDK out of the edge import graph (OMI-N1)."""
    from openai import OpenAI as _OpenAI
    return _OpenAI(*args, **kwargs)
from pydantic import BaseModel


class StructuredOutput(BaseModel):
    name: str
    date: str
    participants: list[str]