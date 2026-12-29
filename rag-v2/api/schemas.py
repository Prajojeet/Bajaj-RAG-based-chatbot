from pydantic import BaseModel
from typing import List

# Request validation
class RunRequest(BaseModel):
    documents: str
    questions: List[str]

# Response validation
class RunResponse(BaseModel):
    answers: List[str]