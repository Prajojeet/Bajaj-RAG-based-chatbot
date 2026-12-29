from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from apps.api.routes import router
from apps.core.config import settings

app=FastAPI()

# Authentication
@app.middleware("http")
async def bearer_auth(request: Request, call_next):
    # Because we have to use it to post requests atleast during testing
    excluded_paths = ["/", "/docs", "/redoc", "/openapi.json"]
    if request.url.path in excluded_paths:
        return await call_next(request)

    auth = request.headers.get("Authorization", "")

    # Compares the starting and uses slicing to compare the actual token
    if not auth.startswith("Bearer ") or auth[len("Bearer "):] != settings.bearer_token:
        return JSONResponse(status_code=401, content={"detail": "Invalid token"})

    return await call_next(request)

@app.get("/")
def health():
    return {"status":"Ok"}

app.include_router(router, prefix=settings.api_prefix)