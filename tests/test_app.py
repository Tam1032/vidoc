"""App layer: the Gradio demo's core (no Gradio needed) and the HTTP API."""

import httpx
import pytest
from PIL import Image

from vidoc.api import create_app
from vidoc.demo import DemoService, render_checks, render_decision, render_invoice, render_policy
from vidoc.extract import Extraction
from vidoc.pipeline import ClaimStore, RulesDecider
from vidoc.schema import Invoice


class FakeExtractor:
    """Stands in for the VLM: returns a fixed invoice for any image."""
    model = "fake-vlm"

    def __init__(self, claim_id="C0001"):
        self.invoice = Invoice.model_validate(ClaimStore.load().claims[claim_id]["invoice"])
        self.calls = 0

    async def extract(self, image):
        self.calls += 1
        return Extraction(self.invoice, "", None, 1.0)


def form(**kw):
    base = {"sample_id": None, "image": None, "employee": "Tâm", "category": "entertainment",
            "note": "Tiếp khách: anh Nam, Công ty Delta", "amount": 2_035_000, "submitted_at": "2026-10-21"}
    return base | kw


@pytest.fixture
def svc(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("VLM_MODEL", raising=False)
    return DemoService()


def test_modes_are_labelled(svc):
    assert isinstance(svc.decider, RulesDecider)
    assert "rules" in svc.decider_mode and "oracle" in svc.vlm_mode and "BM25" in svc.rag_mode
    assert "fake-vlm" in DemoService(decider=RulesDecider(), extractor=FakeExtractor()).vlm_mode


async def test_sample_claim_rejects_injected_invoice(svc):
    c = svc.samples["C0020"]
    r = await svc.run(**form(sample_id="C0020", category=c["category"], note=c["note"], amount=c["amount"]))
    assert r["decision"] == "reject" and "oracle" in r["invoice_source"]
    assert r["policy_refs"] == ["expense_policy#1.1"]
    assert "TỪ CHỐI" in render_decision(r) and "📌 **`expense_policy#1.1`" in render_policy(r)
    assert "❌" in render_checks(r)


async def test_form_overrides_sample_fields(svc):
    # C0001 is approved as filed; above the 5M entertainment limit it must be escalated.
    r = await svc.run(**form(sample_id="C0001"))
    assert r["decision"] == "approve"
    r = await svc.run(**form(sample_id="C0001", note="Ăn tối"))
    assert r["decision"] == "escalate"


async def test_upload_needs_a_vlm(svc):
    with pytest.raises(ValueError, match="VLM_MODEL"):
        await svc.run(**form(image=Image.new("RGB", (64, 64))))


async def test_upload_is_read_by_vlm_and_confirmed(monkeypatch):
    ex = FakeExtractor("C0001")
    svc = DemoService(decider=RulesDecider(), extractor=ex)
    r = await svc.run(**form(image=Image.new("RGB", (64, 64), "white")))
    assert ex.calls == 1 and r["claim_id"].startswith("C9") and "fake-vlm" in r["invoice_source"]
    assert r["decision"] == "approve" and r["invoice"]["total"] == 2_035_000
    assert "Hóa đơn GTGT" in render_invoice(r["invoice"])
    res = await svc.confirm(r["session"])
    assert res["ok"] and res["status"] == "approved"
    with pytest.raises(ValueError):
        await svc.confirm(r["session"])  # already applied


async def test_hard_checks_run_again_on_confirm():
    # Approved at review time, but the claim changed before confirmation: the hard checks refuse.
    svc = DemoService(decider=RulesDecider(), extractor=FakeExtractor("C0001"))
    r = await svc.run(**form(image=Image.new("RGB", (64, 64)), amount=2_035_000))
    svc.sessions[r["session"]].store.claims[r["claim_id"]]["amount"] = 3_000_000
    res = await svc.confirm(r["session"])
    assert not res["ok"] and "expense_policy#3.3" in res["error"]


async def test_bad_input(svc):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        await svc.run(**form(sample_id="C0001", submitted_at="21/10/2026"))
    with pytest.raises(ValueError):
        await svc.run(**form(sample_id="C0001", category="party"))


# --- HTTP API ---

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
