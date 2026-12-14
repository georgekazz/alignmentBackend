"""AlignMe API: upload vocabularies, match their concepts and curate the links."""
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import ensure_schema, get_db
from app.routers import alignment, auth, files, links, projects

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_schema()
    yield


app = FastAPI(
    title="AlignMe API",
    version="2.0.0",
    description="Upload SKOS / RDFS / OWL vocabularies, find matching concepts between two of them, "
                "and curate the resulting links collaboratively.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Skipped-Links"],
)

for r in (auth.router, files.router, projects.router, links.router, alignment.router):
    app.include_router(r)


@app.get("/", tags=["meta"])
def root():
    return {"status": "ok", "docs": "/docs"}


@app.get("/health", tags=["meta"])
@app.get("/db-test", include_in_schema=False)
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "ok"}
    except Exception:  # noqa: BLE001 - details may contain credentials
        logging.getLogger("alignme").exception("Database check failed")
        return {"status": "error", "database": "unreachable"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
