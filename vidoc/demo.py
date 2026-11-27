"""Gradio demo: upload an invoice (or pick a sample claim), fill in the claim, see each pipeline step.

    uv sync --extra demo
    uv run python -m vidoc.demo                 # http://127.0.0.1:7860

Modes, shown at the top of the page so nobody mistakes one for another:

    invoice reading   VLM_MODEL set  -> the vision model reads the image (self-hosted vLLM, or a hosted
                                        model such as gpt-4.1-mini when VLM_BASE_URL is empty)
                      not set        -> only sample claims work, read from their ground-truth labels
    decision          LLM_MODEL set  -> one structured-output LLM call over the checks and retrieved policy
                      not set        -> the hand-coded policy rules (vidoc/baseline.py)

Settings come from the environment or a `.env` file in the repository root.
The core (`DemoService`) has no Gradio dependency so it is tested on its own.
"""

import itertools
import os
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from PIL import Image

from vidoc.pipeline import Refused, Review, RulesDecider, apply, decider_from_env, review
from vidoc.rag import Retriever, openai_embedder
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
    "escalate": "⚠️ CẦN XEM XÉT (needs review)",
}
CHECK_LABEL = {
    "document": "Chứng từ hợp lệ (người mua, loại hóa đơn)",
    "required_fields": "Đủ thông tin bắt buộc",
    "arithmetic": "Số liệu khớp (thành tiền, VAT, tổng)",
    "duplicate": "Không trùng hóa đơn đã thanh toán",
    "deadline": "Nộp trong 30 ngày",
    "amount_vs_invoice": "Số đề nghị không vượt hóa đơn",
    "approval_ceiling": "Không quá trần duyệt tự động 20 triệu",
}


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
    """One review with its own copy of the claims and ledger, so runs do not affect each other."""
    store: ClaimStore
    review: Review
    status: str = "pending"


class DemoService:
    def __init__(self, decider=None, extractor=None, retriever: Retriever | None = None):
        if extractor is None and os.getenv("VLM_MODEL"):
            from vidoc.extract import Extractor
            extractor = Extractor.from_env("VLM")
        self.decider = decider or decider_from_env()
        self.extractor = extractor
        self.retriever = retriever or Retriever.from_dir(embedder=openai_embedder())
        self.samples = ClaimStore.load().claims
        self.sessions: dict[str, Session] = {}
        self._ids = itertools.count(9001)

    # ---- what is running ----------------------------------------------------------------
    @property
    def decider_mode(self) -> str:
        if isinstance(self.decider, RulesDecider):
            return "luật viết tay (rules, không dùng LLM)"
        return f"LLM `{self.decider.name}` (1 lần gọi, output theo JSON Schema)"

    @property
    def vlm_mode(self) -> str:
        if self.extractor is None:
            return "chưa cấu hình VLM: chỉ chạy được claim mẫu, đọc từ nhãn gốc (oracle)"
        where = os.getenv("VLM_BASE_URL") or "OpenAI API"
        return f"VLM `{self.extractor.model}` ({where})"

    @property
    def rag_mode(self) -> str:
        return "hybrid BM25 + dense (RRF)" if self.retriever.vectors is not None else "BM25"

    def mode_markdown(self) -> str:
        upload = "có" if self.extractor else "không (cần đặt VLM_MODEL)"
        return (f"**Đọc hóa đơn:** {self.vlm_mode}  \n"
                f"**Tìm quy chế (RAG):** {self.rag_mode}, {len(self.retriever.chunks)} điều khoản  \n"
                f"**Ra quyết định:** {self.decider_mode}  \n"
                f"**Tải ảnh của bạn lên:** {upload}")

    # ---- running a review ---------------------------------------------------------------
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
        else:
            claim_id = f"C{next(self._ids)}"
            path = Path(tempfile.gettempdir()) / "vidoc_demo" / f"{claim_id}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(path, "JPEG", quality=92)
            store.claims[claim_id] = {"claim_id": claim_id, **fields, "image": str(path)}
            use_vlm = True

        r = await review(store, claim_id, retriever=self.retriever, decider=self.decider,
                         extractor=self.extractor, use_vlm=use_vlm)
        if r.error:
            raise ValueError(f"không đọc được hóa đơn: {r.error}")
        key = f"{claim_id}-{len(self.sessions)}"
        self.sessions[key] = Session(store, r)
        return {"session": key, **r.to_dict()}

    async def confirm(self, session_key: str) -> dict:
        """Apply the proposed decision. The hard checks run again and can still refuse it."""
        s = self.sessions.get(session_key)
        if s is None or s.status != "pending":
            raise ValueError("không có quyết định nào đang chờ xác nhận")
        try:
            out = apply(s.store, s.review)
            s.status = "done"
            return {"ok": True, **out}
        except Refused as exc:
            s.status = "failed"
            return {"ok": False, "error": str(exc)}


# ---- rendering (plain functions, easy to test) ------------------------------------------
def money(n) -> str:
    return f"{int(n):,}".replace(",", ".") + " đ" if n is not None else "—"


def render_decision(r: dict) -> str:
    lines = [f"## {DECISION_LABEL.get(r['decision'], r['decision'])}",
             f"**Claim:** `{r['claim_id']}` · **Hóa đơn đọc từ:** {r['invoice_source']} · "
             f"**Quyết định bởi:** {r['decided_by']}", "", "**Lý do**"]
    lines += [f"- {t}" for t in r["reasons"]]
    if r["policy_refs"]:
        lines += ["", "**Trích dẫn:** " + ", ".join(f"`{x}`" for x in r["policy_refs"])]
    if r["guard_note"]:
        lines += ["", f"🛡️ Guardrail đã sửa quyết định của mô hình: {r['guard_note']}"]
    t = r["timings_ms"]
    lines += ["", f"<small>Thời gian: đọc hóa đơn {t.get('extract', 0)} ms · kiểm tra {t.get('check', 0)} ms · "
                  f"RAG {t.get('retrieve', 0)} ms · quyết định {t.get('decide', 0)} ms"
                  + (f" · {r['tokens']} token" if r["tokens"] else "") + "</small>"]
    return "\n".join(lines)


def render_checks(r: dict) -> str:
    rows = [f"| {'✅' if c['passed'] else '❌'} | {CHECK_LABEL.get(c['name'], c['name'])} | {c['detail']} | "
            f"`{c['ref'].split('#')[1]}` |" for c in r["checks"]]
    return "\n".join(["| | Kiểm tra | Chi tiết | Mục |", "|---|---|---|---|", *rows])


def render_policy(r: dict) -> str:
    if not r["clauses"]:
        return "_Không tìm thấy điều khoản nào._"
    cited = set(r["policy_refs"])
    out = []
    for p in sorted(r["clauses"], key=lambda p: p["id"] not in cited):
        mark = "📌 " if p["id"] in cited else ""
        quote = "\n".join("> " + line for line in p["text"].strip().splitlines())
        out.append(f"{mark}**`{p['id']}` · {p['title']}**\n\n{quote}")
    return ("📌 = được trích dẫn trong quyết định\n\n" if cited else "") + "\n\n".join(out)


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
            image = Image.open(image_path) if not cid and image_path else None
            r = await service.run(sample_id=cid or None, image=image, employee=employee or "", category=category,
                                  note=note or "", amount=amount, submitted_at=(submitted_at or "").strip(),
                                  use_vlm=bool(use_vlm))
        except ValueError as exc:
            raise gr.Error(str(exc))
        return (render_decision(r), render_invoice(r["invoice"]), render_checks(r), render_policy(r),
                r["session"], gr.update(visible=True, interactive=True), "")

    async def on_confirm(key):
        if not key:
            raise gr.Error("Chưa có quyết định nào để xác nhận")
        try:
            res = await service.confirm(key)
        except ValueError as exc:
            raise gr.Error(str(exc))
        if res["ok"]:
            msg = f"✅ Đã ghi nhận: claim `{res['claim_id']}` → **{res['status']}**."
        else:
            msg = f"⛔ Hệ thống từ chối ghi: {res['error']}"
        return msg, gr.update(interactive=False)

    with gr.Blocks(title="ViDoc demo") as ui:
        gr.Markdown("# ViDoc · Duyệt đề nghị thanh toán chi phí\n"
                    "Pipeline cố định: **đọc hóa đơn → kiểm tra bằng code → tìm quy chế (RAG) → quyết định → "
                    "người xác nhận**. Không có gì được ghi vào sổ cái cho tới khi bạn bấm xác nhận.")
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
        confirm_btn = gr.Button("Xác nhận và ghi quyết định", variant="secondary", visible=False)
        confirm_out = gr.Markdown()
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 1. Hóa đơn đã đọc")
                invoice = gr.Markdown()
                gr.Markdown("### 2. Kiểm tra bằng code")
                checks = gr.Markdown()
            with gr.Column():
                gr.Markdown("### 3. Điều khoản tìm được (RAG)")
                policy = gr.Markdown()
        state = gr.State()

        def on_upload(path, cid):
            # A new upload means the user's own invoice, not the sample's.
            return "" if path and cid and path != str(CLAIMS_DIR / samples[cid]["image"]) else gr.update()

        sample.change(pick_sample, sample, [image, employee, category, note, amount, submitted])
        image.upload(on_upload, [image, sample], sample)
        run_btn.click(on_run, [sample, image, employee, category, note, amount, submitted, use_vlm],
                      [decision, invoice, checks, policy, state, confirm_btn, confirm_out])
        confirm_btn.click(on_confirm, state, [confirm_out, confirm_btn])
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
