"""Retrieval over policy and regulation documents: BM25 + optional dense embeddings, fused with RRF.

Chunking follows the structure of the documents, so a chunk is one rule that answers can cite:
  - the company policy (data/policy/*.md) is split at '###' headings ("2.3 Đi lại bằng taxi");
  - legal texts (data/legal/*.txt) are split by Điều; a long Điều by Khoản, a long Khoản by Điểm
    (each Điểm keeps its Khoản's lead-in sentence), and a very short Khoản joins the previous one.
Each chunk carries a header (document > Chương > Điều > Khoản) that is indexed with its text,
its parent Điều (to hand the whole article to the model) and the document's metadata
(number, in force or not) to filter on.

Vietnamese words are often two syllables, so BM25 indexes single syllables plus syllable bigrams.
Dense retrieval uses any OpenAI-compatible /embeddings endpoint (e.g. bge-m3 served by Ollama)
when EMBED_MODEL is set. Two interchangeable indexes: `Retriever` (in memory) and
`QdrantRetriever` (Qdrant, hybrid dense + sparse with RRF and a filter on documents in force).
"""

import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policy"
LEGAL_DIR = Path(__file__).resolve().parent.parent / "data" / "legal"


@dataclass
class Chunk:
    id: str        # e.g. "expense_policy#2.3", "ND-123-2020#D10.K2"
    title: str
    text: str
    source: str
    header: str = ""                            # document > Chương > Điều > Khoản, indexed with the text
    parent: str = ""                            # id of the whole Điều
    meta: dict = field(default_factory=dict)    # so_hieu, tinh_trang, in_force, ...

    @property
    def index_text(self) -> str:
        return f"{self.header or self.title}\n{self.text}"


def split_markdown(path: Path) -> list[Chunk]:
    chunks, title, buf = [], None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            if title:
                chunks.append((title, buf))
            title, buf = line[4:].strip(), []
        elif title and not line.startswith("#"):
            buf.append(line)
    if title:
        chunks.append((title, buf))
    out = []
    for title, lines in chunks:
        num = title.split()[0]
        cid = f"{path.stem}#{num}"
        out.append(Chunk(cid, title, " ".join(l.strip() for l in lines if l.strip()), path.name,
                         f"Quy chế chi tiêu > {title}", cid, {"so_hieu": path.stem, "in_force": True, "searchable": True, "kind": "policy"}))
    return out


# ---- legal texts: Chương > Điều > Khoản > Điểm -----------------------------------------------
CHUONG = re.compile(r"^Chương\s+([IVXLC]+)\b\.?\s*(.*)$")
DIEU = re.compile(r"^Điều\s+(\d+[a-z]?)\.\s*(.*)$")
KHOAN = re.compile(r"^(\d+)\.\s+(.*)$")
DIEM = re.compile(r"^([a-zđ])\)\s+(.*)$")
META = re.compile(r"^([A-Z_]+):\s*(.*)$")
MAX_WORDS, MIN_WORDS = 300, 35   # about 400 and 50 tokens of Vietnamese


def read_legal(path: Path) -> tuple[dict, list[str]]:
    """A legal .txt starts with 'KEY: value' lines, then '---', then the text (see data/legal/README.md)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    meta, body = {}, lines
    if "---" in lines:
        cut = lines.index("---")
        meta = {m.group(1).lower(): m.group(2).strip() for l in lines[:cut] if (m := META.match(l.strip()))}
        body = lines[cut + 1:]
    meta["in_force"] = not meta.get("tinh_trang", "").lower().startswith("hết hiệu lực toàn bộ")
    # HOP_NHAT_TAI: the official consolidated text (VBHN) that already contains this document; search that one
    meta["searchable"] = meta["in_force"] and not meta.get("hop_nhat_tai")
    meta["kind"] = "legal"
    return meta, body


PHU_LUC = re.compile(r"^(?:Phụ lục|PHỤ LỤC)(?:\s+([IVXLC0-9]+[A-Z]?(?:\.[A-Z0-9]+)?))?\s*$")
FOOTNOTE = re.compile(r"^\[\d+\]\s")
QUOTE_END = re.compile(r"[”\"][.;,]*$")


def split_legal(path: Path, max_words: int = MAX_WORDS, min_words: int = MIN_WORDS) -> list[Chunk]:
    """Chunks of one legal text. Quoted amending text (a paragraph starting with “ up to its closing ”)
    stays inside the Khoản that quotes it; appendices and forms become their own chunks; footnotes of
    consolidated texts ([1] ...) are dropped; any chunk still too long is cut into windows."""
    meta, body = read_legal(path)
    doc, code = meta.get("so_hieu", path.stem), path.stem
    articles, appendices, chuong, art, khoan, quoted = [], [], "", None, None, False

    def add_text(line):
        if khoan is None:
            art["intro"].append(line)
        elif khoan["diem"]:
            khoan["diem"][-1][1] += " " + line
        else:
            khoan["lead"] += " " + line

    for raw in body:
        line = raw.strip()
        if not line:
            continue
        if FOOTNOTE.match(line):
            break                                   # notes of a consolidated text come last
        if (m := PHU_LUC.match(line)) and not quoted:
            appendices.append({"so": m.group(1) or str(len(appendices) + 1), "lines": []})
            continue
        if appendices:
            appendices[-1]["lines"].append(line)
            continue
        if quoted and (m := DIEU.match(line)) and art and m.group(1) == str(int(re.sub(r"\D", "", art["so"]) or 0) + 1):
            quoted = False                          # an unclosed quote: the next article ends it
        if quoted:                                  # inside text quoted by an amending document
            add_text(line)
            quoted = not QUOTE_END.search(line)
            continue
        if line.startswith("“") and art is not None:
            add_text(line)
            quoted = not QUOTE_END.search(line)
            continue
        if m := CHUONG.match(line):
            chuong, art, khoan = f"Chương {m.group(1)}" + (f". {m.group(2)}" if m.group(2) else ""), None, None
        elif m := DIEU.match(line):
            art = {"so": m.group(1), "ten": m.group(2), "chuong": chuong, "intro": [], "khoan": []}
            articles.append(art)
            khoan = None
        elif art is None:
            if chuong and line.isupper() and "." not in chuong:   # chapter name on its own line
                chuong = f"{chuong}. {line.capitalize()}"
            continue
        elif (m := KHOAN.match(line)) and not DIEM.match(line):
            khoan = {"so": m.group(1), "lead": m.group(2), "diem": []}
            art["khoan"].append(khoan)
        elif (m := DIEM.match(line)) and khoan is not None:
            khoan["diem"].append([m.group(1), m.group(2)])
        else:
            add_text(line)

    def khoan_text(k):
        return " ".join([f"{k['so']}. {k['lead']}"] + [f"{a}) {t}" for a, t in k["diem"]])

    out = []
    for a in articles:
        aid = f"{code}#D{a['so']}"
        title = f"Điều {a['so']}. {a['ten']}".strip()
        base = " > ".join(x for x in (doc, a["chuong"], title) if x)
        khoans = [k for k in a["khoan"] if k["lead"].strip().rstrip(".").lower() != "bãi bỏ"]
        full = " ".join(a["intro"] + [khoan_text(k) for k in khoans])
        if len(full.split()) <= max_words:
            out.append(Chunk(aid, title, full, path.name, base, aid, meta))
            continue
        pieces: list[Chunk] = []
        if a["intro"]:
            pieces.append(Chunk(aid + ".intro", title, " ".join(a["intro"]), path.name, base, aid, meta))
        for k in khoans:
            kid, kh, text = f"{aid}.K{k['so']}", f"{base} > Khoản {k['so']}", khoan_text(k)
            if len(text.split()) > max_words and k["diem"]:
                if len(k["lead"].split()) > min_words:
                    pieces.append(Chunk(kid, title, f"{k['so']}. {k['lead']}", path.name, kh, aid, meta))
                for letter, t in k["diem"]:
                    lead = " ".join(k["lead"].split()[:60])
                    pieces.append(Chunk(f"{kid}.{letter}", title, f"{lead} {letter}) {t}", path.name,
                                        f"{kh} > Điểm {letter}", aid, meta))
            elif len(text.split()) < min_words and pieces and pieces[-1].id.startswith(aid + ".K"):
                prev = pieces[-1]
                prev.id, prev.header, prev.text = f"{prev.id}+K{k['so']}", f"{prev.header}, {k['so']}", f"{prev.text} {text}"
            else:
                pieces.append(Chunk(kid, title, text, path.name, kh, aid, meta))
        out += pieces
    for ap in appendices:
        pid, title = f"{code}#PL{ap['so']}", f"Phụ lục {ap['so']}"
        out.append(Chunk(pid, title, " ".join(ap["lines"]), path.name, f"{doc} > {title}", pid,
                         {**meta, "phu_luc": True}))
    return unique_ids(c for chunk in out for c in windows(chunk, max_words))


def windows(c: Chunk, max_words: int) -> list[Chunk]:
    """Last resort for text without Khoản/Điểm structure (tables, forms): consecutive windows."""
    words = c.text.split()
    if len(words) <= max_words * 3 // 2:
        return [c]
    n = math.ceil(len(words) / max_words)
    size = math.ceil(len(words) / n)
    return [Chunk(f"{c.id}.p{i + 1}", c.title, " ".join(words[i * size:(i + 1) * size]), c.source,
                  f"{c.header} (phần {i + 1}/{n})", c.parent, c.meta) for i in range(n)]


def unique_ids(chunks) -> list[Chunk]:
    seen, out = Counter(), []
    for c in chunks:
        seen[c.id] += 1
        if seen[c.id] > 1:
            c.id = f"{c.id}~{seen[c.id]}"
        out.append(c)
    return out


def load_chunks(policy_dir: Path = POLICY_DIR, legal_dir: Path = LEGAL_DIR) -> list[Chunk]:
    chunks = [c for p in sorted(policy_dir.glob("*.md")) for c in split_markdown(p)]
    if legal_dir.exists():
        chunks += [c for p in sorted(legal_dir.glob("*.txt")) for c in split_legal(p)]
    return chunks


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower())
    words = re.findall(r"[\wà-ỹđ]+", text)
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = sum(self.lens) / max(1, len(docs))
        df = Counter(t for d in self.docs for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, ln in zip(self.docs, self.lens):
            s = 0.0
            for t in query:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    score = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] += 1 / (k + rank + 1)
    return [i for i, _ in score.most_common()]


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder=None):
        self.chunks = chunks
        self.bm25 = BM25([tokens(c.index_text) for c in chunks])
        self.embedder = embedder
        self.vectors = embed_all(embedder, [c.index_text for c in chunks]) if embedder else None

    @classmethod
    def from_dir(cls, path: Path = POLICY_DIR, embedder=None, legal_dir: Path = LEGAL_DIR) -> "Retriever":
        return cls(load_chunks(path, legal_dir), embedder)

    def search(self, query: str, k: int = 3, mode: str = "hybrid", in_force_only: bool = True,
               scope: str | None = None) -> list[Chunk]:
        """scope: None (everything), "policy" (company policy) or "legal" (legal texts)."""
        hits = self._search(query, len(self.chunks), mode)
        return [c for c in hits if (c.meta.get("searchable", True) or not in_force_only)
                and (scope is None or c.meta.get("kind") == scope)][:k]

    def _search(self, query: str, k: int, mode: str) -> list[Chunk]:
        bm = self.bm25.scores(tokens(query))
        bm_rank = sorted(range(len(bm)), key=lambda i: -bm[i])
        if mode == "bm25" or self.vectors is None:
            order = bm_rank
        else:
            q = self.embedder([query])[0]
            sims = [sum(a * b for a, b in zip(q, v)) for v in self.vectors]
            dense_rank = sorted(range(len(sims)), key=lambda i: -sims[i])
            order = dense_rank if mode == "dense" else rrf([bm_rank, dense_rank])
        return [self.chunks[i] for i in order[:k]]


def embed_all(embedder, texts: list[str], batch: int = 64) -> list[list[float]]:
    return [v for i in range(0, len(texts), batch) for v in embedder(texts[i:i + batch])]


# ---- Qdrant ------------------------------------------------------------------------------------
def sparse_vector(text: str, avg_len: float | None = None, k1: float = 1.5, b: float = 0.75):
    """BM25 as a sparse vector: Qdrant multiplies by IDF (Modifier.IDF), so a document vector carries
    the saturated, length-normalised term frequency and a query vector carries 1 per term."""
    import zlib
    toks = tokens(text)
    counts = Counter(zlib.crc32(t.encode()) for t in toks)
    if avg_len is None:
        return list(counts), [1.0] * len(counts)
    norm = k1 * (1 - b + b * len(toks) / avg_len)
    return list(counts), [tf * (k1 + 1) / (tf + norm) for tf in counts.values()]


class QdrantRetriever:
    """Same interface as Retriever, backed by Qdrant: a dense and a sparse vector per chunk, fused with RRF.

    location: ":memory:", a folder (embedded Qdrant, no server) or an http URL (Docker / cloud).
    """
    COLLECTION = "policy_chunks"

    def __init__(self, chunks: list[Chunk], embedder=None, location: str = ":memory:", recreate: bool = True):
        from qdrant_client import QdrantClient, models

        self.m, self.chunks, self.embedder = models, chunks, embedder
        self.by_point = {i: c for i, c in enumerate(chunks)}
        if location.startswith("http"):
            self.client = QdrantClient(url=location)
        else:
            self.client = QdrantClient(location=":memory:") if location == ":memory:" else QdrantClient(path=location)
        exists = self.client.collection_exists(self.COLLECTION)
        if exists and not recreate and self.client.count(self.COLLECTION).count == len(chunks):
            return
        if exists:
            self.client.delete_collection(self.COLLECTION)
        vectors = embed_all(embedder, [c.index_text for c in chunks]) if embedder else None
        self.client.create_collection(
            self.COLLECTION,
            vectors_config={"dense": models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)}
            if vectors else {},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
        points, avg_len = [], sum(len(tokens(c.index_text)) for c in chunks) / max(1, len(chunks))
        for i, c in enumerate(chunks):
            idx, val = sparse_vector(c.index_text, avg_len)
            vec = {"bm25": models.SparseVector(indices=idx, values=val)}
            if vectors:
                vec["dense"] = vectors[i]
            points.append(models.PointStruct(id=i, vector=vec, payload={
                "chunk_id": c.id, "header": c.header, "text": c.text, "parent": c.parent,
                "so_hieu": c.meta.get("so_hieu", ""), "in_force": bool(c.meta.get("in_force", True)),
                "searchable": bool(c.meta.get("searchable", True)),
                "kind": c.meta.get("kind", "policy")}))
        self.client.upsert(self.COLLECTION, points)

    def search(self, query: str, k: int = 3, mode: str = "hybrid", in_force_only: bool = True,
               scope: str | None = None) -> list[Chunk]:
        m = self.m
        must = [m.FieldCondition(key="searchable", match=m.MatchValue(value=True))] if in_force_only else []
        must += [m.FieldCondition(key="kind", match=m.MatchValue(value=scope))] if scope else []
        flt = m.Filter(must=must) if must else None
        idx, val = sparse_vector(query)
        sparse = m.SparseVector(indices=idx, values=val)
        if mode == "bm25" or not self.embedder:
            res = self.client.query_points(self.COLLECTION, query=sparse, using="bm25", limit=k, query_filter=flt)
        else:
            dense = self.embedder([query])[0]
            if mode == "dense":
                res = self.client.query_points(self.COLLECTION, query=dense, using="dense", limit=k, query_filter=flt)
            else:
                res = self.client.query_points(
                    self.COLLECTION, limit=k, query=m.FusionQuery(fusion=m.Fusion.RRF),
                    prefetch=[m.Prefetch(query=sparse, using="bm25", limit=max(20, k), filter=flt),
                              m.Prefetch(query=dense, using="dense", limit=max(20, k), filter=flt)])
        return [self.by_point[p.id] for p in res.points]


def build_retriever(embedder=None):
    """VECTOR_DB=qdrant (default) or memory. QDRANT_LOCATION: ':memory:', a folder, or http://host:6333."""
    chunks = load_chunks()
    if os.getenv("VECTOR_DB", "qdrant") == "memory":
        return Retriever(chunks, embedder)
    location = os.getenv("QDRANT_LOCATION", ":memory:")
    # A folder or server keeps the index between runs; QDRANT_REBUILD=1 rebuilds it after the texts change.
    rebuild = location == ":memory:" or os.getenv("QDRANT_REBUILD") == "1"
    return QdrantRetriever(chunks, embedder, location, recreate=rebuild)


def openai_embedder(model: str | None = None, base_url: str | None = None, api_key: str | None = None):
    """Returns a function texts -> unit vectors, or None when EMBED_MODEL is not configured."""
    model = model or os.getenv("EMBED_MODEL")
    if not model:
        return None
    from openai import OpenAI

    client = OpenAI(base_url=base_url or os.getenv("EMBED_BASE_URL") or None,
                    api_key=api_key or os.getenv("EMBED_API_KEY") or os.getenv("OPENAI_API_KEY") or "x")

    def embed(texts: list[str]) -> list[list[float]]:
        vecs = [d.embedding for d in client.embeddings.create(model=model, input=texts).data]
        return [[x / (math.sqrt(sum(y * y for y in v)) or 1) for x in v] for v in vecs]

    return embed
