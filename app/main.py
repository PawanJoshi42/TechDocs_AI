from fastapi import FastAPI
from app.core.config import settings
from app.api.health import router as health_router
from app.api.documents import router as documents_router

app = FastAPI(
    title=settings.APP_NAME,
    description="A RAG-based AI Technical Knowledge Assistant",
    version="0.1.0",
    debug=settings.DEBUG
)

# Health API
app.include_router(
    health_router,
    prefix=settings.API_V1_PREFIX,
    tags=["Health"]
)

# Document API
app.include_router(
    documents_router,
    prefix=f"{settings.API_V1_PREFIX}/documents",
    tags=["Documents"]
)

@app.get("/")
def home():

    return {
        "message": "Welcome to TechDocs AI!",
        "status": "running"
    }
