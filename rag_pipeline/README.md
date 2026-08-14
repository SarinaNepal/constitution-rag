# Constitution RAG — Setup Steps

## 1. Install pgvector extension
```bash
# Ubuntu/Debian
sudo apt install postgresql-16-pgvector   # match your postgres version

# Or build from source: https://github.com/pgvector/pgvector#installation
```

## 2. Create the database and run schema
```bash
createdb constitution_db
psql constitution_db -f schema.sql
```

## 3. Set your connection string
```bash
export DATABASE_URL="postgresql://youruser:yourpass@localhost:5432/constitution_db"
```

## 4. Install Python deps
```bash
pip install -r requirements.txt
```

## 5. Load the data
```bash
python load_data.py
```

## 6. Generate embeddings (one-time, takes a few minutes — downloads the model first run)
```bash
python generate_embeddings.py
```

## 7. Build the vector index (run manually in psql after embeddings are populated)
```sql
CREATE INDEX idx_articles_embedding ON articles
  USING ivfflat (embedding vector_cosine_ops) WITH (lists = 20);
```

## 8. Test retrieval
```bash
python retrieve.py
```

You should see Article 16 returned exactly for the lookup, and 2-3 relevant
articles returned for the semantic search — ideally Article 16 itself should
rank near the top for a query like "right to live with dignity".

## Next step
Wire `retrieve.py`'s two functions into a FastAPI endpoint that also calls
an LLM API to generate the simplified explanation. Ask Claude for that
scaffold when you're ready.
