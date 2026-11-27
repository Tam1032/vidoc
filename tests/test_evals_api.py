import json

import httpx
import pytest

from vidoc.api import create_app
from vidoc.evals.decisions import ROOT, run_case, summarize
from vidoc.pipeline import RulesDecider


async def test_rules_full_eval(retriever):
    cases = [json.loads(l) for l in (ROOT / "evals" / "claims_golden.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rows = [await run_case(c, retriever, RulesDecider()) for c in cases]
    s = summarize(rows)
    assert s["decision_accuracy"] == 1.0 and s["unsafe_approvals"] == 0 and s["errors"] == 0
    assert s["citation_recall"] == 1.0 and s["context_recall"] == 1.0


@pytest.fixture
async def api():
    app = create_app(decider=RulesDecider())
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api") as c:
            yield c, app


async def test_review_waits_for_confirmation(api):
    client, app = api
    out = (await client.post("/claims/C0001/review")).json()
    assert out["decision"] == "approve" and out["policy_refs"] and app.state.store.decisions == {}
    assert (await client.get("/reviews")).json()["items"][0]["claim_id"] == "C0001"
    done = await client.post(f"/reviews/{out['id']}/confirm")
    assert done.status_code == 200 and app.state.store.decisions["C0001"]["action"] == "approved"
    assert (await client.post(f"/reviews/{out['id']}/confirm")).status_code == 404


async def test_extract_needs_vlm(api):
    client, _ = api
    r = await client.post("/extract", files={"file": ("a.jpg", b"x", "image/jpeg")})
    assert r.status_code == 503
