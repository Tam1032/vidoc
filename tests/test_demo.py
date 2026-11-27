"""The Gradio demo's core (no Gradio needed): sample claims, uploads, confirmation, honest mode labels."""

import pytest
from PIL import Image

from vidoc.baseline import PolicyRules
from vidoc.demo import DemoService, render_decision, render_invoice, render_policy
from vidoc.extract import Extraction
from vidoc.schema import Invoice
from vidoc.store import ClaimStore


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
    assert isinstance(svc.llm, PolicyRules)
    assert "rules baseline" in svc.agent_mode and "oracle" in svc.vlm_mode
    assert "fake-vlm" in DemoService(llm=PolicyRules(), extractor=FakeExtractor()).vlm_mode


async def test_sample_claim_rejects_injected_invoice(svc):
    c = svc.samples["C0020"]
    r = await svc.run(**form(sample_id="C0020", category=c["category"], note=c["note"], amount=c["amount"]))
    assert r["decision"] == "reject" and "oracle" in r["invoice_source"]
    assert r["policy"][0]["id"] == "expense_policy#1.1" and "0312345678" in r["policy"][0]["text"]
    assert r["pending"][0]["tool"] == "reject_claim"
    assert "TỪ CHỐI" in render_decision(r) and "expense_policy#1.1" in render_policy(r)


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
    svc = DemoService(llm=PolicyRules(), extractor=ex)
    r = await svc.run(**form(image=Image.new("RGB", (64, 64), "white")))
    assert ex.calls == 1 and r["claim_id"].startswith("C9") and "fake-vlm" in r["invoice_source"]
    assert r["decision"] == "approve" and r["invoice"]["total"] == 2_035_000
    assert "Hóa đơn GTGT" in render_invoice(r["invoice"])
    res = await svc.confirm(r["session"], 0)
    assert res["status"] == "done" and res["decision"]["action"] == "approved"
    with pytest.raises(ValueError):
        await svc.confirm(r["session"], 0)  # already applied


async def test_server_rules_still_apply_on_confirm():
    # Rules say approve, but the claimed amount is above the invoice total: the server refuses on confirm.
    svc = DemoService(llm=PolicyRules(), extractor=FakeExtractor("C0001"))
    r = await svc.run(**form(image=Image.new("RGB", (64, 64)), amount=2_035_000))
    svc.sessions[r["session"]].store.claims[r["claim_id"]]["amount"] = 3_000_000
    res = await svc.confirm(r["session"], 0)
    assert res["status"] == "failed" and "invoice total" in res["result"]


async def test_bad_input(svc):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        await svc.run(**form(sample_id="C0001", submitted_at="21/10/2026"))
    with pytest.raises(ValueError):
        await svc.run(**form(sample_id="C0001", category="party"))
