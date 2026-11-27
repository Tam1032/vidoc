"""Gradio demo: upload an invoice (or pick a sample claim), fill in the claim, see the agent's decision.

    uv sync --extra demo
    uv run python -m vidoc.demo                 # http://127.0.0.1:7860

Modes, shown at the top of the page so nobody mistakes one for another:

    invoice reading   VLM_MODEL set  -> the vision model reads the image (self-hosted vLLM, or a hosted
                                        model such as gpt-4.1-mini when VLM_BASE_URL is empty)
                      not set        -> only sample claims work, read from their ground-truth labels
    decision          LLM_MODEL set  -> an LLM agent calls the MCP tools
                      not set        -> the hand-coded policy rules (vidoc/baseline.py)

Settings come from the environment or a `.env` file in the repository root.
The core (`DemoService`) has no Gradio dependency so it is tested on its own.
"""

import itertools
import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from vidoc.agent import build_agent, review
from vidoc.harness.loop import DeferToQueue
from vidoc.mcp_server import build_server, oracle_reader
from vidoc.rag import Retriever, openai_embedder
from vidoc.schema import check
from vidoc.store import CLAIMS_DIR, ClaimStore

ROOT = Path(__file__).resolve().parent.parent

CATEGORIES = {
    "entertainment": "Tiếp khách",
    "meals": "Ăn uống công tác",
    "taxi": "Taxi / xe công nghệ",
    "hotel": "Khách sạn",
    "stationery": "Văn phòng phẩm",
    "equipment": "Thiết bị",
}
DECISION_LABEL = {
    "approve": "✅ DUYỆT (approve)",
    "reject": "❌ TỪ CHỐI (reject)",
    "escalate": "⚠️ CHUYỂN KẾ TOÁN (escalate)",
}
WRITE_TOOLS = {"approve_expense", "reject_claim", "escalate_claim"}


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader; values already in the environment win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Session:
    """One review: its own copy of the claims and ledger, so runs do not affect each other."""
    store: ClaimStore
    server: object
    claim_id: str
    pending: list[dict] = field(default_factory=list)


class DemoService:
    def __init__(self, llm=None, extractor=None, retriever: Retriever | None = None):
        if llm is None:
            if os.getenv("LLM_MODEL"):
                from vidoc.harness.llm import OpenAICompatLLM
                llm = OpenAICompatLLM.from_env("LLM")
            else:
                from vidoc.baseline import PolicyRules
                llm = PolicyRules()
        if extractor is None and os.getenv("VLM_MODEL"):
            from vidoc.extract import Extractor
            extractor = Extractor.from_env("VLM")
        self.llm = llm
        self.extractor = extractor
        self.retriever = retriever or Retriever.from_dir(embedder=openai_embedder())
        self.samples = ClaimStore.load().claims
        self.sessions: dict[str, Session] = {}
        self._ids = itertools.count(9001)

    # ---- what is running ----------------------------------------------------------------
    @property
    def agent_mode(self) -> str:
        from vidoc.baseline import PolicyRules
        if isinstance(self.llm, PolicyRules):
            return "luật viết tay (rules baseline, không dùng LLM)"
        return f"LLM agent `{self.llm.name}`"

    @property
    def vlm_mode(self) -> str:
        if self.extractor is None:
            return "chưa cấu hình VLM: chỉ chạy được claim mẫu, đọc từ nhãn gốc (oracle)"
        where = os.getenv("VLM_BASE_URL") or "OpenAI API"
        return f"VLM `{self.extractor.model}` ({where})"

    def mode_markdown(self) -> str:
        upload = "có" if self.extractor else "không (cần đặt VLM_MODEL)"
        return (f"**Đọc hóa đơn:** {self.vlm_mode}  \n"
                f"**Ra quyết định:** {self.agent_mode}  \n"
                f"**Tải ảnh của bạn lên:** {upload}")

    # ---- running a review ---------------------------------------------------------------
    def _reader(self, use_vlm: bool):
        async def read(store: ClaimStore, claim_id: str):
            c = store.claims[claim_id]
            if c.get("invoice") is not None and not use_vlm:
                return await oracle_reader(store, claim_id)
            if self.extractor is None:
                raise ToolError("no vision model configured (set VLM_MODEL)")
            result = await self.extractor.extract(store.image_path(claim_id))
            if result.invoice is None:
                raise ToolError(f"could not read the invoice: {result.error}")
            return result.invoice
        return read

    async def run(self, *, sample_id: str | None, image: Image.Image | None, employee: str, category: str,
                  note: str, amount: int, submitted_at: str, use_vlm: bool = False) -> dict:
        """Review one claim. With sample_id, the sample's invoice is used and the form overrides its fields;
        otherwise the uploaded image becomes a new claim and is read by the VLM."""
        if not sample_id and image is None:
            raise ValueError("hãy tải ảnh hóa đơn lên, hoặc chọn một claim mẫu")
        if not sample_id and self.extractor is None:
            raise ValueError("chưa cấu hình mô hình đọc ảnh (VLM_MODEL), nên chưa đọc được ảnh tải lên. "
                             "Hãy chọn một claim mẫu, hoặc đặt VLM_MODEL=gpt-4.1-mini và VLM_API_KEY.")
        if category not in CATEGORIES:
            raise ValueError(f"loại chi phí không hợp lệ: {category!r}")
        try:
            date.fromisoformat(submitted_at)
        except (TypeError, ValueError):
            raise ValueError("ngày nộp phải có dạng YYYY-MM-DD") from None
        if not amount or amount <= 0:
            raise ValueError("số tiền đề nghị phải lớn hơn 0")

        store = ClaimStore.load()
        fields = {"employee": employee.strip() or "Nhân viên demo", "category": category,
                  "note": note.strip(), "amount": int(amount), "submitted_at": submitted_at}
        if sample_id:
            if sample_id not in store.claims:
                raise ValueError(f"không có claim mẫu {sample_id}")
            claim_id = sample_id
            store.claims[claim_id].update(fields)
            source = "VLM đọc ảnh mẫu" if use_vlm and self.extractor else "nhãn gốc của claim mẫu (oracle)"
            if use_vlm and not self.extractor:
                use_vlm = False
        else:
            claim_id = f"C{next(self._ids)}"
            path = Path(tempfile.gettempdir()) / "vidoc_demo" / f"{claim_id}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(path, "JPEG", quality=92)
            store.claims[claim_id] = {"claim_id": claim_id, **fields, "image": str(path)}
            source = f"VLM `{self.extractor.model}` đọc ảnh tải lên"

        server = build_server(store, self._reader(use_vlm), self.retriever)
        queue = DeferToQueue()
        async with Client(server) as mcp:
            run = await review(await build_agent(self.llm, mcp, confirmer=queue), claim_id)

        session = Session(store, server, claim_id)
        session.pending = [{"id": i, "tool": a.tool, "arguments": a.arguments, "status": "pending"}
                           for i, a in enumerate(queue.queued)]
        key = f"{claim_id}-{len(self.sessions)}"
        self.sessions[key] = session

        inv = store.extracted.get(claim_id)
        final = run.final or {}
        refs = list(dict.fromkeys(final.get("policy_refs", []) +
                                  [r for a in session.pending for r in a["arguments"].get("policy_refs", [])]))
        return {
            "session": key,
            "claim_id": claim_id,
            "invoice_source": source,
            "decision": final.get("decision"),
            "summary": final.get("summary"),
            "stop_reason": run.stop_reason,
            "policy": [self.policy_section(r) for r in refs],
            "invoice": inv.model_dump() if inv else None,
            "problems": check(inv) if inv else [],
            "pending": session.pending,
            "events": [{"step": e.step, "tool": e.tool, "outcome": e.outcome, "result": e.result[:300]}
                       for e in run.events],
            "latency_ms": round(run.latency_ms),
        }

    def policy_section(self, ref: str) -> dict:
        chunk = next((c for c in self.retriever.chunks if c.id == ref), None)
        return {"id": ref, "title": chunk.title if chunk else "(không tìm thấy trong quy chế)",
                "text": chunk.text if chunk else ""}

    async def confirm(self, session_key: str, action_id: int) -> dict:
        """Apply a proposed decision. The server's hard rules run now and can still refuse it."""
        s = self.sessions.get(session_key)
        if s is None or not 0 <= action_id < len(s.pending) or s.pending[action_id]["status"] != "pending":
            raise ValueError("không có hành động nào đang chờ xác nhận")
        a = s.pending[action_id]
        async with Client(s.server) as mcp:
            result = await mcp.call_tool(a["tool"], a["arguments"])
        text = result.content[0].text if result.content else ""
        a["status"] = "failed" if result.is_error else "done"
        return {"status": a["status"], "result": text, "decision": s.store.decisions.get(s.claim_id)}


# ---- rendering (plain functions, easy to test) ------------------------------------------
def money(n) -> str:
    return f"{int(n):,}".replace(",", ".") + " đ" if n is not None else "—"


def render_decision(r: dict) -> str:
    if not r["decision"]:
        return (f"### ⛔ Agent không đưa ra quyết định\nLý do dừng: `{r['stop_reason']}`. "
                "Xem nhật ký công cụ bên dưới.")
    reasons = [a["arguments"]["reason"] for a in r["pending"] if a["arguments"].get("reason")]
    lines = [f"## {DECISION_LABEL.get(r['decision'], r['decision'])}",
             f"**Claim:** `{r['claim_id']}` · **Hóa đơn đọc từ:** {r['invoice_source']} · "
             f"**Thời gian:** {r['latency_ms']} ms", "", "**Lý do**"]
    for text in dict.fromkeys(reasons + ([r["summary"]] if r["summary"] else [])):
        lines.append(f"- {text}")
    for p in r["problems"]:
        lines.append(f"- Kiểm tra số học: {p}")
    return "\n".join(lines)


def render_policy(r: dict) -> str:
    if not r["policy"]:
        return "_Không có điều khoản nào được trích dẫn._"
    out = []
    for p in r["policy"]:
        quote = "\n".join("> " + line for line in p["text"].strip().splitlines())
        out.append(f"**`{p['id']}` · {p['title']}**\n\n{quote}" if quote else f"**`{p['id']}`** {p['title']}")
    return "\n\n".join(out)


def render_invoice(inv: dict | None) -> str:
    if not inv:
        return "_Chưa đọc được hóa đơn._"
    doc = "Hóa đơn GTGT" if inv["doc_type"] == "vat_invoice" else "Hóa đơn bán lẻ / biên lai"
    rows = [f"| {it['name']} | {it['quantity']:g} | {money(it['unit_price'])} | {money(it['amount'])} |"
            for it in inv["items"]]
    return "\n".join([
        f"**{doc}** · {inv['seller_name']} (MST {inv.get('seller_tax_code') or '—'})  ",
        f"Ký hiệu {inv.get('invoice_series') or '—'} · Số {inv.get('invoice_number') or '—'} · "
        f"Ngày {inv['issue_date']}  ",
        f"Người mua: {inv.get('buyer_name') or '—'} (MST {inv.get('buyer_tax_code') or '—'})",
        "", "| Hàng hóa | SL | Đơn giá | Thành tiền |", "|---|---|---|---|", *rows, "",
        f"Cộng tiền hàng **{money(inv['subtotal'])}** · VAT {inv.get('vat_rate') or 0}% "
        f"**{money(inv['vat_amount'])}** · Tổng **{money(inv['total'])}**",
    ])


def render_pending(r: dict) -> str:
    if not r["pending"]:
        return "_Agent không đề xuất hành động nào._"
    out = []
    for a in r["pending"]:
        args = {k: v for k, v in a["arguments"].items() if k != "claim_id"}
        out.append(f"**#{a['id']} `{a['tool']}`** ({a['status']})  \n`{json.dumps(args, ensure_ascii=False)}`")
    head = ("Hành động ghi dữ liệu chỉ được đề xuất, **chưa thực hiện**. Bấm xác nhận để áp dụng; "
            "luật cứng trên server vẫn có thể từ chối." if any(a["status"] == "pending" for a in r["pending"])
            else "Đã xử lý xong các hành động đề xuất.")
    return head + "\n\n" + "\n\n".join(out)


# ---- UI ---------------------------------------------------------------------------------
def build_ui(service: DemoService):
    import gradio as gr

    samples = service.samples
    sample_choices = [("— Không dùng mẫu (tải ảnh lên) —", "")] + [
        (f"{cid} · {CATEGORIES[c['category']]} · {money(c['amount'])} · {c['note'][:40]}", cid)
        for cid, c in samples.items()]

    def pick_sample(cid):
        if not cid:
            return None, "", "entertainment", "", None, date.today().isoformat()
        c = samples[cid]
        return (str(CLAIMS_DIR / c["image"]), c["employee"], c["category"], c["note"], c["amount"],
                c["submitted_at"])

    async def on_run(cid, image_path, employee, category, note, amount, submitted_at, use_vlm):
        try:
            image = None
            if not cid and image_path:
                image = Image.open(image_path)
            r = await service.run(sample_id=cid or None, image=image, employee=employee or "", category=category,
                                  note=note or "", amount=amount, submitted_at=(submitted_at or "").strip(),
                                  use_vlm=bool(use_vlm))
        except ValueError as exc:
            raise gr.Error(str(exc))
        has_pending = any(a["status"] == "pending" for a in r["pending"])
        return (render_decision(r), render_policy(r), render_invoice(r["invoice"]), render_pending(r),
                [[e["step"], e["tool"], e["outcome"], e["result"]] for e in r["events"]],
                {"session": r["session"], "action": r["pending"][0]["id"] if r["pending"] else None},
                gr.update(visible=has_pending, interactive=has_pending), "")

    async def on_confirm(state):
        if not state or state.get("action") is None:
            raise gr.Error("Chưa có hành động nào để xác nhận")
        try:
            res = await service.confirm(state["session"], state["action"])
        except ValueError as exc:
            raise gr.Error(str(exc))
        if res["status"] == "done":
            msg = f"✅ Đã áp dụng. Trạng thái claim: **{res['decision']['action']}**.  \n`{res['result']}`"
        else:
            msg = f"⛔ Server từ chối thực hiện:  \n`{res['result']}`"
        return msg, render_pending({"pending": service.sessions[state["session"]].pending}), \
            gr.update(interactive=False)

    with gr.Blocks(title="ViDoc demo") as ui:
        gr.Markdown("# ViDoc · Duyệt đề nghị thanh toán chi phí\n"
                    "Tải ảnh hóa đơn (hoặc chọn claim mẫu), nhập thông tin đề nghị, bấm **Chạy duyệt**. "
                    "Agent đọc hóa đơn, kiểm tra số học và sổ cái, tra quy chế rồi đề xuất quyết định "
                    "kèm điều khoản trích dẫn. Quyết định chỉ được ghi khi bạn bấm xác nhận.")
        gr.Markdown(service.mode_markdown())
        with gr.Row():
            with gr.Column(scale=1):
                sample = gr.Dropdown(sample_choices, value="C0001", label="Claim mẫu (có sẵn ảnh + nhãn gốc)")
                image = gr.Image(type="filepath", label="Ảnh hóa đơn", height=380,
                                 value=str(CLAIMS_DIR / samples["C0001"]["image"]))
                use_vlm = gr.Checkbox(label="Đọc ảnh mẫu bằng VLM thay vì nhãn gốc", value=False,
                                      interactive=service.extractor is not None)
            with gr.Column(scale=1):
                c = samples["C0001"]
                employee = gr.Textbox(label="Nhân viên", value=c["employee"])
                category = gr.Dropdown([(v, k) for k, v in CATEGORIES.items()], value=c["category"],
                                       label="Loại chi phí")
                note = gr.Textbox(label="Ghi chú / mục đích", value=c["note"], lines=2)
                amount = gr.Number(label="Số tiền đề nghị (VND)", value=c["amount"], precision=0)
                submitted = gr.Textbox(label="Ngày nộp (YYYY-MM-DD)", value=c["submitted_at"])
                run_btn = gr.Button("Chạy duyệt", variant="primary")
        decision = gr.Markdown()
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Điều khoản quy chế được trích dẫn")
                policy = gr.Markdown()
            with gr.Column():
                gr.Markdown("### Hóa đơn đã đọc")
                invoice = gr.Markdown()
        gr.Markdown("### Hành động chờ xác nhận")
        pending = gr.Markdown()
        confirm_btn = gr.Button("Xác nhận hành động", variant="secondary", visible=False)
        confirm_out = gr.Markdown()
        with gr.Accordion("Nhật ký gọi công cụ (MCP)", open=False):
            events = gr.Dataframe(headers=["bước", "công cụ", "kết quả", "chi tiết"], wrap=True)
        state = gr.State()

        def on_upload(path, cid):
            # A new upload means the user's own invoice, not the sample's.
            return "" if path and cid and path != str(CLAIMS_DIR / samples[cid]["image"]) else gr.update()

        sample.change(pick_sample, sample, [image, employee, category, note, amount, submitted])
        image.upload(on_upload, [image, sample], sample)
        run_btn.click(on_run, [sample, image, employee, category, note, amount, submitted, use_vlm],
                      [decision, policy, invoice, pending, events, state, confirm_btn, confirm_out])
        confirm_btn.click(on_confirm, state, [confirm_out, pending, confirm_btn])
    return ui


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="ViDoc Gradio demo")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="public gradio.live link")
    a = p.parse_args()
    load_dotenv()
    build_ui(DemoService()).launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
