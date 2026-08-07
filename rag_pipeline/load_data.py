"""
Loads constitution_articles.json into the Postgres `articles` table.
Run schema.sql first.

Usage:
    python load_data.py

Requires env var DATABASE_URL, e.g.:
    postgresql://user:password@localhost:5432/constitution_db
"""
import json
import os
import psycopg2

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://localhost:5432/constitution_db")
JSON_PATH = "constitution_articles.json"

def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        articles = json.load(f)

    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    inserted = 0
    for a in articles:
        cur.execute(
            """
            INSERT INTO articles (id, part_no, part_title, article_no, title, text_en)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                part_no = EXCLUDED.part_no,
                part_title = EXCLUDED.part_title,
                article_no = EXCLUDED.article_no,
                title = EXCLUDED.title,
                text_en = EXCLUDED.text_en
            """,
            (a["id"], a["part_no"], a["part_title"], a["article_no"], a["title"], a["text_en"]),
        )
        inserted += 1

    conn.commit()
    cur.close()
    conn.close()
    print(f"Loaded {inserted} articles into Postgres.")

if __name__ == "__main__":
    main()
