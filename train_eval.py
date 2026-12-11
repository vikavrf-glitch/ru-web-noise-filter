"""Обучение и оценка фильтра шума: TF-IDF + логистическая регрессия.

Что делает скрипт:
1. Объединяет data/sample.jsonl и data/labels.csv. Положительный класс — noise.
2. Сравнивает базовые линии (мажоритарный класс, простые правила) и три варианта
   TF-IDF (слова, символьные n-граммы, оба).
3. Оценивает модели двумя способами:
   - отложенная выборка 30% (как в постановке задачи);
   - повторная стратифицированная кросс-валидация 5×5 на всех данных
     (на 300 примерах одна отложенная выборка даёт шумную оценку).
4. Для лучшей модели получает out-of-fold предсказания для всех документов
   и выгружает ошибки в reports/errors.md для ручного разбора.
5. Сохраняет самые весомые признаки, PR-кривую и сводку в reports/.

    python src/train_eval.py
"""
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, average_precision_score)
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import FeatureUnion, Pipeline

SEED = 42
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*ill-defined.*")
DATA = Path("data")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)


# ---------------------------------------------------------------- данные
def load() -> pd.DataFrame:
    docs = pd.read_json(DATA / "sample.jsonl", lines=True)
    labels = pd.read_csv(DATA / "labels.csv", dtype={"noise_type": str, "comment": str})
    labels = labels.drop_duplicates("id", keep="last")
    df = docs.merge(labels, on="id", how="inner")
    df["noise_type"] = df["noise_type"].fillna("")
    df["comment"] = df["comment"].fillna("")
    df["y"] = (df["label"] == "noise").astype(int)
    # Модель видит тот же фрагмент, что и разметчик.
    df["x"] = df["text_for_annotation"]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- базовые линии
TERMINAL = re.compile(r"[.!?…»\"')]\s*$")
CYR = re.compile(r"[а-яё]", re.I)
LAT = re.compile(r"[a-z]", re.I)


class RuleBaseline(BaseEstimator, ClassifierMixin):
    """Эвристики в духе C4/Gopher, пороги заданы заранее и не подбирались.

    noise, если выполнено хотя бы одно:
      - меньше 40% непустых строк заканчиваются знаком конца предложения;
      - кириллица составляет меньше 70% букв;
      - в документе меньше 50 слов.
    """

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    @staticmethod
    def _score(t: str) -> float:
        lines = [l for l in t.splitlines() if l.strip()]
        term = np.mean([bool(TERMINAL.search(l)) for l in lines]) if lines else 0.0
        c, l = len(CYR.findall(t)), len(LAT.findall(t))
        cyr_share = c / (c + l) if c + l else 0.0
        n_words = len(t.split())
        return float(term < 0.4 or cyr_share < 0.7 or n_words < 50)

    def predict(self, X):
        return np.array([int(self._score(t)) for t in X])

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.c_[1 - p, p]


# ---------------------------------------------------------------- модели
def word_vec():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True,
                           token_pattern=r"(?u)\b\w+\b", min_df=2, max_df=0.9,
                           sublinear_tf=True)


def char_vec():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True,
                           min_df=2, max_features=50_000, sublinear_tf=True)


def tuned(vectorizer):
    """LR с подбором C внутренней кросс-валидацией (только на train-части).

    LogisticRegressionCV подбирает C на уже посчитанных признаках, поэтому
    векторизатор обучается один раз на каждый внешний фолд.
    """
    clf = LogisticRegressionCV(Cs=[0.3, 1, 3, 10, 30], scoring="f1", class_weight="balanced",
                               solver="liblinear", max_iter=5000,
                               cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


MODELS = {
    "majority": lambda: DummyClassifier(strategy="most_frequent"),
    "rules": lambda: RuleBaseline(),
    "tfidf_word+lr": lambda: tuned(word_vec()),
    "tfidf_char+lr": lambda: tuned(char_vec()),
    "tfidf_word+char+lr": lambda: tuned(FeatureUnion([("w", word_vec()), ("c", char_vec())])),
}


def prf(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1, 0], zero_division=0)
    return {"noise_precision": p[0], "noise_recall": r[0], "noise_f1": f[0],
            "good_precision": p[1], "good_recall": r[1], "good_f1": f[1],
            "macro_f1": (f[0] + f[1]) / 2}


# ---------------------------------------------------------------- основной сценарий
def main() -> None:
    df = load()
    X, y = df["x"].to_numpy(), df["y"].to_numpy()
    n_noise = int(y.sum())
    print(f"Документов: {len(df)}, noise: {n_noise} ({n_noise/len(df):.0%})")

    # 1. Отложенная выборка
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.3,
                                      stratify=y, random_state=SEED)
    holdout = {}
    for name, make in MODELS.items():
        m = make().fit(X[idx_tr], y[idx_tr])
        pred = m.predict(X[idx_te])
        holdout[name] = prf(y[idx_te], pred)
        holdout[name]["confusion[[tn,fp],[fn,tp]]"] = confusion_matrix(y[idx_te], pred, labels=[0, 1]).tolist()
        if isinstance(m, Pipeline):
            holdout[name]["best_C"] = float(m.named_steps["clf"].C_[0])
        print(f"[holdout] {name:22s} noise P={holdout[name]['noise_precision']:.2f} "
              f"R={holdout[name]['noise_recall']:.2f} F1={holdout[name]['noise_f1']:.2f}")

    # 2. Повторная кросс-валидация
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    scoring = {"noise_precision": "precision", "noise_recall": "recall",
               "noise_f1": "f1", "macro_f1": "f1_macro"}
    cv = {}
    for name, make in MODELS.items():
        res = cross_validate(make(), X, y, cv=rcv, scoring=scoring, n_jobs=-1)
        cv[name] = {k: (float(np.mean(res[f"test_{k}"])), float(np.std(res[f"test_{k}"])))
                    for k in scoring}
        print(f"[cv 5x5]  {name:22s} noise F1={cv[name]['noise_f1'][0]:.2f}±{cv[name]['noise_f1'][1]:.2f}")

    best = max((n for n in MODELS if n.startswith("tfidf")), key=lambda n: cv[n]["noise_f1"][0])
    print(f"Лучшая модель по CV: {best}")

    # 3. Out-of-fold предсказания лучшей модели для разбора ошибок
    oof = cross_val_predict(MODELS[best](), X, y, method="predict_proba",
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    df["p_noise"] = oof
    df["pred"] = (oof >= 0.5).astype(int)
    df["error"] = np.where(df["pred"] == df["y"], "",
                           np.where(df["pred"] == 1, "FP (good→noise)", "FN (noise→good)"))
    df[["id", "url", "label", "noise_type", "unsure", "p_noise", "pred", "error", "comment"]] \
        .to_csv(REPORTS / "oof_predictions.csv", index=False)
    oof_metrics = prf(y, df["pred"])
    oof_metrics["average_precision"] = float(average_precision_score(y, oof))

    # полнота по типам шума и доля ошибок среди сомнительных
    by_type = (df[df.y == 1].groupby("noise_type")
               .apply(lambda g: pd.Series({"n": len(g), "caught": int(g.pred.sum()),
                                           "recall": g.pred.mean()}), include_groups=False)
               .sort_values("n", ascending=False))
    by_unsure = df.groupby("unsure").apply(
        lambda g: pd.Series({"n": len(g), "error_rate": (g.pred != g.y).mean()}), include_groups=False)

    # 4. PR-кривая и пороги
    prec, rec, thr = precision_recall_curve(y, oof)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    ax.plot(rec, prec, color="#2a6f97", lw=2)
    ax.axhline(y.mean(), color="#999", ls="--", lw=1, label=f"доля шума = {y.mean():.2f}")
    ax.set_xlabel("Recall (noise)"); ax.set_ylabel("Precision (noise)")
    ax.set_title(f"PR-кривая, out-of-fold, {best}\nAP = {oof_metrics['average_precision']:.2f}", fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(REPORTS / "pr_curve.png"); plt.close(fig)

    thresholds = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        m = prf(y, (oof >= t).astype(int))
        thresholds.append({"threshold": t, "noise_precision": m["noise_precision"],
                           "noise_recall": m["noise_recall"],
                           "share_dropped": float((oof >= t).mean())})

    # 5. Признаки: обучаем лучшую модель на всех данных
    final = MODELS[best]().fit(X, y)
    vec, clf = final.named_steps["tfidf"], final.named_steps["clf"]
    names = [n.replace("w__", "слово: ").replace("c__", "символы: ")
             for n in vec.get_feature_names_out()]
    coef = clf.coef_[0]
    order = np.argsort(coef)
    top_noise = [(names[i], float(coef[i])) for i in order[::-1][:30]]
    top_good = [(names[i], float(coef[i])) for i in order[:30]]

    # ---------------------------------------------------------------- сохранение
    summary = {"n_docs": len(df), "n_noise": n_noise, "best_model": best,
               "holdout": holdout, "cv_5x5": cv, "oof_best": oof_metrics,
               "thresholds": thresholds,
               "recall_by_noise_type": by_type.reset_index().to_dict("records"),
               "error_rate_by_unsure": by_unsure.reset_index().to_dict("records"),
               "top_noise_features": top_noise, "top_good_features": top_good}
    (REPORTS / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                     default=float), encoding="utf-8")
    write_results_md(summary, by_type, by_unsure)
    write_errors_md(df)
    print("Готово: reports/results.md, reports/errors.md, reports/pr_curve.png")


def fmt(x):
    return f"{x:.2f}"


def write_results_md(s, by_type, by_unsure) -> None:
    L = [f"# Результаты (сгенерировано src/train_eval.py)\n",
         f"Документов: **{s['n_docs']}**, из них noise: **{s['n_noise']}** "
         f"({s['n_noise']/s['n_docs']:.0%}). Положительный класс: noise.\n",
         "## Кросс-валидация 5×5 (среднее ± ст. откл.)\n",
         "| модель | P noise | R noise | F1 noise | macro F1 |", "|---|---|---|---|---|"]
    for n, m in s["cv_5x5"].items():
        L.append(f"| {n} | " + " | ".join(f"{m[k][0]:.2f} ± {m[k][1]:.2f}"
                 for k in ["noise_precision", "noise_recall", "noise_f1", "macro_f1"]) + " |")
    L += ["", "## Отложенная выборка 30%\n",
          "| модель | P noise | R noise | F1 noise | P good | R good | F1 good | матрица [[tn,fp],[fn,tp]] |",
          "|---|---|---|---|---|---|---|---|"]
    for n, m in s["holdout"].items():
        L.append(f"| {n} | " + " | ".join(fmt(m[k]) for k in
                 ["noise_precision", "noise_recall", "noise_f1", "good_precision", "good_recall", "good_f1"])
                 + f" | {m['confusion[[tn,fp],[fn,tp]]']} |")
    o = s["oof_best"]
    L += ["", f"## Лучшая модель: `{s['best_model']}`, out-of-fold по всем документам\n",
          f"P noise = {fmt(o['noise_precision'])}, R noise = {fmt(o['noise_recall'])}, "
          f"F1 noise = {fmt(o['noise_f1'])}, average precision = {fmt(o['average_precision'])}\n",
          "![PR-кривая](pr_curve.png)\n", "### Выбор порога\n",
          "| порог | P noise | R noise | доля выброшенных документов |", "|---|---|---|---|"]
    for t in s["thresholds"]:
        L.append(f"| {t['threshold']} | {fmt(t['noise_precision'])} | {fmt(t['noise_recall'])} | {t['share_dropped']:.0%} |")
    L += ["", "### Полнота по типам шума\n", by_type.to_markdown(floatfmt=".2f"), "",
          "### Ошибки на уверенной и сомнительной разметке\n", by_unsure.to_markdown(floatfmt=".2f"), "",
          "### Признаки с наибольшим весом\n", "| → noise | вес | → good | вес |", "|---|---|---|---|"]
    for (a, wa), (b, wb) in zip(s["top_noise_features"], s["top_good_features"]):
        L.append(f"| «{a}» | {wa:.2f} | «{b}» | {wb:.2f} |")
    (REPORTS / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_errors_md(df: pd.DataFrame) -> None:
    err = df[df.error != ""].copy()
    err["conf"] = (err.p_noise - 0.5).abs()
    err = err.sort_values(["error", "conf"], ascending=[True, False])
    L = ["# Ошибки лучшей модели (out-of-fold)\n",
         f"Всего ошибок: {len(err)} из {len(df)}. Внутри группы сортировка от самых уверенных ошибок.\n",
         "Поле «Разбор» заполняется вручную.\n"]
    for _, r in err.iterrows():
        excerpt = r.x[:700].replace("\n", " ⏎ ")
        L += [f"## {r.id} · {r.error} · p(noise) = {r.p_noise:.2f}",
              f"- разметка: **{r.label}** {('/ ' + r.noise_type) if r.noise_type else ''}"
              f"{' (unsure)' if r.unsure else ''}; url: {r.url}",
              f"- комментарий разметчика: {r.comment or '—'}",
              f"\n> {excerpt}{'…' if len(r.x) > 700 else ''}\n",
              "**Разбор:** \n"]
    (REPORTS / "errors.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
