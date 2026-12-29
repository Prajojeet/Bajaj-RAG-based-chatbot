from fastapi import APIRouter
from apps.api.schemas import RunRequest, RunResponse

# Create Router
router=APIRouter()

@router.post("/hackrx/run")
async def query(req: RunRequest):
    return  RunResponse(answers=["TODO" for _ in req.questions])