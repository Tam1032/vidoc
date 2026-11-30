"""HTTP service.

    POST /extract                  upload an invoice image, get fields + arithmetic problems
    POST /claims/{id}/review       run the pipeline; the decision is proposed, not applied
    GET  /reviews                  proposed decisions waiting for confirmation
    POST /reviews/{n}/confirm      apply a proposed decision (hard checks run again)
"""

import io
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from vidoc.pipeline import ClaimStore, Refused, apply, decider_from_env, load_dotenv, review
from vidoc.rag import Retriever, openai_embedder
from vidoc.schema import check

log = logging.getLogger("vidoc.api")


def create_app(decider=None, extractor=None, store: ClaimStore | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = store or ClaimStore.load()
        app.state.extractor = extractor
        if app.state.extractor is None and os.getenv("VLM_MODEL"):
            from vidoc.extract import Extractor
            app.state.extractor = Extractor.from_env("VLM")
        app.state.decider = decider or decider_from_env()
        if app.state.decider.name == "rules":
            log.warning("LLM_MODEL is not set; the hand-coded policy rules decide")
        app.state.retriever = Retriever.from_dir(embedder=openai_embedder())
        app.state.reviews = []
        yield

    app = FastAPI(title="ViDoc", version="2.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        ex = app.state.extractor
        return {"ok": True, "decider": app.state.decider.name, "vlm": ex.model if ex else "oracle (ground truth)"}

    @app.post("/extract")
    async def extract(file: UploadFile):
        if app.state.extractor is None:
            raise HTTPException(503, "set VLM_MODEL (and VLM_BASE_URL for vLLM) to enable extraction")
        img = Image.open(io.BytesIO(await file.read()))
        r = await app.state.extractor.extract(img)
        if r.invoice is None:
            raise HTTPException(422, f"model output did not match the schema: {r.error}")
        return {"invoice": r.invoice.model_dump(), "problems": check(r.invoice), "latency_ms": round(r.latency_ms)}

    @app.post("/claims/{claim_id}/review")
    async def review_claim(claim_id: str):
        if claim_id not in app.state.store.claims:
            raise HTTPException(404, "no such claim")
        r = await review(app.state.store, claim_id, retriever=app.state.retriever, decider=app.state.decider,
                         extractor=app.state.extractor)
        if r.error:
            raise HTTPException(422, r.error)
        n = len(app.state.reviews)
        app.state.reviews.append({"id": n, "status": "pending", "review": r})
        return {"id": n, "status": "pending", **r.to_dict()}

    @app.get("/reviews")
    def pending():
        return {"items": [{"id": x["id"], "claim_id": x["review"].claim_id, "decision": x["review"].decision}
                          for x in app.state.reviews if x["status"] == "pending"]}

    @app.post("/reviews/{n}/confirm")
    def confirm(n: int):
        if n >= len(app.state.reviews) or app.state.reviews[n]["status"] != "pending":
            raise HTTPException(404, "no pending review with that id")
        x = app.state.reviews[n]
        try:
            result = apply(app.state.store, x["review"])
        except Refused as exc:
            x["status"] = "failed"
            raise HTTPException(409, str(exc))
        x["status"] = "done"
        return {"id": n, "status": "done", **result}

    return app


load_dotenv()
app = create_app()
