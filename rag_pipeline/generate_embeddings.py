"""
python generate_embeddings.py            # embed rows whose embedding is NULL
python generate_embeddings.py --all      # re-embed everything
python generate_embeddings.py --verify   # report DB/corpus consistency only
"""
import argparse
import json
import config
from db import get_conn, to_pgvector

MAX_TOKENS = 512


def passage_text(title, body):
    return f"passage: {title}. {body}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*), COUNT(embedding) FROM articles")
        total, embedded = cur.fetchone()
        with open(config.CORPUS_PATH, encoding="utf-8") as f:
            n_corpus = len(json.load(f))
        print(f"DB rows: {total} | with embedding: {embedded} | corpus JSON: {n_corpus}")
        if total != n_corpus:
            print("WARNING: DB and corpus JSON differ.")
        if args.verify:
            return

        cur.execute("SELECT id, title, text_en FROM articles "
                    + ("" if args.all else "WHERE embedding IS NULL ") + "ORDER BY id")
        rows = cur.fetchall()
        if not rows:
            print("Nothing to embed."); return

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.EMBED_MODEL)
        texts = [passage_text(t, b) for _, t, b in rows]
        n_trunc = sum(len(model.tokenizer.tokenize(t)) > MAX_TOKENS for t in texts)
        print(f"Embedding {len(rows)} articles; {n_trunc} exceed {MAX_TOKENS} tokens and will be truncated.")

        vecs = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=True)
        for (aid, _, _), v in zip(rows, vecs):
            cur.execute("UPDATE articles SET embedding = %s::vector WHERE id = %s", (to_pgvector(v), aid))
    print(f"Stored {len(rows)} embeddings.")


if __name__ == "__main__":
    main()