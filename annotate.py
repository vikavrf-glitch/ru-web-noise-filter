"""Простая консольная разметка: показывает документ, спрашивает метку, сохраняет в CSV.

Можно прерывать (Ctrl+C) и продолжать: уже размеченные id пропускаются.

    python src/annotate.py

Клавиши:
    g          — good
    n <тип>    — noise, например: n seo / n boilerplate / n list / n mt / n adult / n broken / n fragment
    добавьте ? в конце, если не уверены:  g?   n seo?
    после метки через | можно оставить комментарий:  n mt | кальки с английского
    s          — пропустить, q — выйти
"""
import csv
import json
import shutil
import textwrap
from pathlib import Path

SAMPLE = Path("data/sample.jsonl")
LABELS = Path("data/labels.csv")
FIELDS = ["id", "label", "noise_type", "unsure", "comment"]
NOISE_TYPES = {"seo", "boilerplate", "list", "mt", "adult", "broken", "fragment"}


def load_done() -> set:
    if not LABELS.exists():
        return set()
    with LABELS.open(encoding="utf-8") as f:
        return {row["id"] for row in csv.DictReader(f)}


def parse(answer: str):
    comment = ""
    if "|" in answer:
        answer, comment = (s.strip() for s in answer.split("|", 1))
    unsure = answer.endswith("?")
    answer = answer.rstrip("?").strip()
    parts = answer.split()
    if parts == ["g"]:
        return {"label": "good", "noise_type": "", "unsure": int(unsure), "comment": comment}
    if len(parts) == 2 and parts[0] == "n" and parts[1] in NOISE_TYPES:
        return {"label": "noise", "noise_type": parts[1], "unsure": int(unsure), "comment": comment}
    return None


def main() -> None:
    docs = [json.loads(l) for l in SAMPLE.open(encoding="utf-8")]
    done = load_done()
    new_file = not LABELS.exists()
    width = min(shutil.get_terminal_size().columns, 110)

    with LABELS.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        todo = [d for d in docs if d["id"] not in done]
        for k, d in enumerate(todo, 1):
            print("\n" + "=" * width)
            print(f"[{len(done) + k}/{len(docs)}] {d['id']}  {d['url']}  ({d['n_chars']} симв.)")
            print("-" * width)
            for line in d["text_for_annotation"].splitlines():
                print(textwrap.fill(line, width) if line else "")
            if d["n_chars"] > len(d["text_for_annotation"]):
                print(f"... [обрезано, всего {d['n_chars']} симв.]")
            while True:
                ans = input("\nметка> ").strip()
                if ans == "q":
                    return
                if ans == "s":
                    break
                row = parse(ans)
                if row:
                    w.writerow({"id": d["id"], **row})
                    f.flush()
                    break
                print("Не понял. Примеры: g | g? | n seo | n mt? | n list | коммент")


if __name__ == "__main__":
    main()
