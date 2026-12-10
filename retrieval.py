"""Read-only dense retrieval over the papers pinned in the corpus manifest."""

import argparse
import json
import os
import re
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


PAPERS = Path(__file__).resolve().parent / "papers"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHUNK_TOKENS = 200
OVERLAP_TOKENS = 32
SECTION_START = re.compile(
    r"(?m)(?=^(?:Abstract[ \t]*$|[1-9]\d*(?:\.\d+)*[ \t]+[A-Z][^\n]*$))"
)


class Passage(TypedDict):
    source_id: str
    title: str
    page: int
    text: str


def _page_chunks(text, tokenizer):
    offsets = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )["offset_mapping"]
    for start in range(0, len(offsets), CHUNK_TOKENS - OVERLAP_TOKENS):
        stop = min(start + CHUNK_TOKENS, len(offsets))
        yield text[offsets[start][0]:offsets[stop - 1][1]]
        if stop == len(offsets):
            break


def _read_passages(tokenizer) -> list[Passage]:
    passages = []
    manifest = json.loads((PAPERS / "manifest.json").read_text(encoding="utf-8"))
    for source in manifest:
        pdf = (PAPERS / source["file"]).read_bytes()
        if sha256(pdf).hexdigest() != source["sha256"]:
            raise ValueError(f"PDF checksum differs from the manifest: {source['file']}")
        pages = PdfReader(BytesIO(pdf)).pages
        if len(pages) != source["pages"]:
            raise ValueError(f"PDF page count differs from the manifest: {source['file']}")

        for page_number, page in enumerate(pages, start=1):
            text = page.extract_text() or ""
            # Start a new window at common paper section headings.
            for section in SECTION_START.split(text):
                for chunk in _page_chunks(section, tokenizer):
                    passages.append(Passage(
                        source_id=source["source_id"],
                        title=source["title"],
                        page=page_number,
                        text=chunk,
                    ))
    if not passages:
        raise ValueError("No extractable passages in the paper corpus.")
    return passages


def _cached_vectors(model, embedding_texts):
    fingerprint = sha256(json.dumps([MODEL, MODEL_REVISION, embedding_texts]).encode()).hexdigest()
    cache_root = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache_file = cache_root / "investigator-agent" / f"{fingerprint}.npy"
    shape = (len(embedding_texts), model.get_embedding_dimension())
    try:
        vectors = np.load(cache_file, allow_pickle=False)
        if vectors.shape == shape and np.isfinite(vectors).all():
            return vectors
    except (OSError, ValueError, EOFError):
        pass

    vectors = model.encode(embedding_texts, normalize_embeddings=True, show_progress_bar=False)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_file.parent, delete=False) as stream:
            staging = Path(stream.name)
            try:
                np.save(stream, vectors, allow_pickle=False)
                stream.close()
                staging.replace(cache_file)
            finally:
                staging.unlink(missing_ok=True)
    except OSError:
        pass  # Search can continue when the local cache is unavailable.
    return vectors


@lru_cache(maxsize=1)
def _index():
    model = SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu", token=False)
    passages = _read_passages(model.tokenizer)
    # Clean PDF line wrapping for embeddings while keeping the cited text intact.
    embedding_texts = [
        " ".join(re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", passage["text"]).split())
        for passage in passages
    ]
    return model, passages, _cached_vectors(model, embedding_texts)


def search(query: str, *, limit: int = 5) -> list[Passage]:
    """Return the closest passages and their 1-indexed physical PDF pages."""
    query = query.strip()
    if not query:
        raise ValueError("Enter a nonempty query.")
    if limit < 1:
        raise ValueError("Limit must be positive.")
    model, passages, vectors = _index()
    if len(model.tokenizer.encode(query)) > model.max_seq_length:
        raise ValueError(f"Query exceeds the {model.max_seq_length}-token model limit.")
    # For a setup followed by a single direct question, search the question.
    focus = query
    if query.endswith("?") and query.count("?") == 1:
        focus = re.split(r"(?<=[.!])\s+", query)[-1]
    vector = model.encode(focus, normalize_embeddings=True, show_progress_bar=False)
    # A dot product of normalized vectors gives cosine similarity.
    ranked = np.argsort(-(vectors @ vector), kind="stable").tolist()
    best = ranked[:limit]

    # Include the highest-ranked paper's abstract as research context when
    # the result set has room and its matching passages lack that summary.
    if len(best) > 1:
        lead_source = passages[best[0]]["source_id"]
        summary = next(
            (index for index in ranked
             if passages[index]["source_id"] == lead_source
             and passages[index]["text"].startswith("Abstract\n")),
            None,
        )
        if summary is not None and summary not in best:
            best[-1] = summary

    return [passages[index].copy() for index in best]


def main():
    parser = argparse.ArgumentParser(description="Search the local research papers.")
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    try:
        results = search(args.query, limit=args.limit)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
