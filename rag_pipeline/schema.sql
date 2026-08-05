CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY,
    part_no TEXT NOT NULL,
    part_title TEXT NOT NULL,
    article_no TEXT NOT NULL,
    title TEXT NOT NULL,
    text_en TEXT NOT NULL,
    embedding VECTOR(1024)  -- intfloat/multilingual-e5-large
);

-- Indexed (B-tree) lookup on article_no; the primary key is id, so this is not a PK lookup.
CREATE INDEX IF NOT EXISTS idx_articles_article_no ON articles (article_no);

-- No ANN index: with 308 rows an exact sequential scan is exact and fast.