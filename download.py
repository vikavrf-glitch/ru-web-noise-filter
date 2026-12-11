"""Скачивает случайную выборку русских документов из mC4 (allenai/c4, русская часть).

Читает напрямую один файл-шард русской части mC4 (без перебора всего
репозитория), берёт первые --pool документов и выбирает из них --n случайных.
Результат: data/sample.jsonl с полями id, url, text, text_for_annotation, n_chars.

Пример:
    python src/download.py --n 300 --pool 5000 --seed 42
"""
import argparse
import gzip
import io
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/datasets/allenai/c4/resolve/main/"
       "multilingual/c4-ru.tfrecord-00000-of-04096.json.gz")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300, help="сколько документов взять")
    p.add_argument("--pool", type=int, default=5000,
                   help="из скольких первых документов шарда выбирать")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-chars", type=int, default=3000,
                   help="длина фрагмента для разметки (полный текст тоже сохраняется)")
    p.add_argument("--url", default=URL)
    p.add_argument("--out", default="data/sample.jsonl")
    args = p.parse_args()

    print(f"Открываю {args.url}", flush=True)
    try:
        resp = urllib.request.urlopen(args.url, timeout=60)
    except urllib.error.HTTPError as e:
        sys.exit(f"Сервер ответил ошибкой {e.code}. Пришлите это сообщение целиком.")
    except urllib.error.URLError as e:
        sys.exit(f"Не удалось подключиться: {e.reason}. Проверьте интернет.")

    pool, seen = [], set()
    with gzip.GzipFile(fileobj=resp) as gz:
        for line in io.TextIOWrapper(gz, encoding="utf-8"):
            doc = json.loads(line)
            text = doc["text"].strip()
            if not text or text in seen:  # точные дубли не нужны
                continue
            seen.add(text)
            pool.append({"url": doc.get("url", ""), "text": text})
            if len(pool) % 500 == 0:
                print(f"  прочитано {len(pool)} из {args.pool}", flush=True)
            if len(pool) >= args.pool:
                break
    resp.close()

    if len(pool) < args.n:
        sys.exit(f"Прочитано только {len(pool)} документов, нужно {args.n}.")

    chosen = random.Random(args.seed).sample(pool, args.n)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, d in enumerate(chosen):
            rec = {"id": f"mc4ru_{i:04d}", "url": d["url"], "text": d["text"],
                   "text_for_annotation": d["text"][: args.max_chars],
                   "n_chars": len(d["text"])}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Сохранено {args.n} документов в {out}", flush=True)


if __name__ == "__main__":
    main()
