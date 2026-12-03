
import json
import re
import csv
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = Path("analysis_results/classifications.jsonl")
OUTPUT_DIR = Path("analysis_results/phenomena_analysis")

# Порог семантического сходства.
# Чем выше — тем строже объединение.
# Рекомендуется начать с 0.38.
SIMILARITY_THRESHOLD = 0.03

# Количество условных частей последовательности.
N_PERIODS = 5

# Учитываем только статьи с такой релевантностью
# при расчете бизнес-показателей.
RELEVANT_VALUES = {"high", "medium"}


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_articles():

    articles = []
    seen = set()

    with INPUT_FILE.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, 1):

            if not line.strip():
                continue

            try:
                article = json.loads(line)
            except json.JSONDecodeError:
                print(f"Некорректная строка: {line_number}")
                continue

            article_id = article.get("id")

            if article_id and article_id in seen:
                continue

            if article_id:
                seen.add(article_id)

            if not article.get("phenomenon"):
                continue

            articles.append(article)

    return articles


# ============================================================
# 2. TEXT PREPROCESSING
# ============================================================

def normalize_text(text):

    text = str(text).lower().strip()

    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^а-яёa-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text


def prepare_documents(articles):

    documents = []

    for article in articles:

        phenomenon = normalize_text(
            article.get("phenomenon", "")
        )

        topic = normalize_text(
            article.get("topic", "")
        )

        # Явление имеет больший вес, чем общая тема.
        document = (
            phenomenon + " " +
            phenomenon + " " +
            topic
        )

        documents.append(document)

    return documents


# ============================================================
# 3. TF-IDF REPRESENTATION
# ============================================================

def build_similarity_matrix(documents):

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True
    )

    vectorizer = FeatureUnion([
        ("word", word_vectorizer),
        ("char", char_vectorizer)
    ])

    matrix = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(matrix)

    return similarity


# ============================================================
# 4. HIERARCHICAL CLUSTERING
# Average linkage, without external API.
# ============================================================

def cluster_articles(similarity):

    n = len(similarity)

    clusters = {
        i: [i] for i in range(n)
    }

    while True:

        cluster_ids = list(clusters.keys())

        best_similarity = -1
        best_pair = None

        for pos, cluster_a in enumerate(cluster_ids):

            for cluster_b in cluster_ids[pos + 1:]:

                members_a = clusters[cluster_a]
                members_b = clusters[cluster_b]

                # Среднее сходство всех пар между группами.
                score = similarity[
                    np.ix_(members_a, members_b)
                ].mean()

                if score > best_similarity:

                    best_similarity = score
                    best_pair = (cluster_a, cluster_b)

        if best_pair is None:
            break

        if best_similarity < SIMILARITY_THRESHOLD:
            break

        a, b = best_pair

        clusters[a].extend(clusters[b])
        del clusters[b]

    result = list(clusters.values())

    # Сначала самые крупные группы.
    result.sort(key=len, reverse=True)

    return result


# ============================================================
# 5. CLUSTER REPRESENTATIVE
# ============================================================

def get_representative(members, similarity):

    if len(members) == 1:
        return members[0]

    best_index = None
    best_score = -1

    for i in members:

        score = np.mean([
            similarity[i][j]
            for j in members
            if j != i
        ])

        if score > best_score:

            best_score = score
            best_index = i

    return best_index


# ============================================================
# 6. AGGREGATE CLUSTER INFORMATION
# ============================================================

def aggregate_cluster(cluster_id, members, articles, similarity):

    group_articles = [
        articles[i] for i in members
    ]

    representative_index = get_representative(
        members, similarity
    )

    representative = articles[representative_index]

    relevance = Counter(
        str(a.get("business_relevance", "unknown")).lower()
        for a in group_articles
    )

    signals = Counter(
        a.get("signal_type", "unknown")
        for a in group_articles
    )

    financial_needs = Counter(
        a.get("financial_need", "unknown")
        for a in group_articles
    )

    segments = Counter()

    for article in group_articles:

        value = article.get("segment", "")

        if not value:
            continue

        for segment in re.split(r"[,;/]", str(value)):

            segment = segment.strip()

            if segment:
                segments[segment] += 1

    original_topics = Counter(
        a.get("topic", "unknown")
        for a in group_articles
    )

    phenomena = Counter(
        a.get("phenomenon", "unknown")
        for a in group_articles
    )

    relevant_count = sum(
        relevance[x] for x in RELEVANT_VALUES
    )

    high_count = relevance["high"]

    return {

        "cluster_id": cluster_id,

        "phenomenon": representative.get("phenomenon", ""),

        "topic": representative.get("topic", ""),

        "articles": len(group_articles),

        "business_relevant": relevant_count,

        "high_relevance": high_count,

        "medium_relevance": relevance["medium"],

        "low_relevance": relevance["low"],

        "other_relevance": relevance["none"] + relevance["unknown"],

        "unique_topics": len(original_topics),

        "top_topics": original_topics.most_common(5),

        "top_phenomena": phenomena.most_common(10),

        "signals": signals.most_common(),

        "financial_needs": financial_needs.most_common(),

        "segments": segments.most_common(10),

        "members": members
    }


# ============================================================
# 7. SEQUENCE ANALYSIS
# ============================================================

def analyze_sequence(clusters, articles):

    n = len(articles)

    result = []

    for period in range(N_PERIODS):

        start = period * n // N_PERIODS
        end = (period + 1) * n // N_PERIODS

        period_articles = articles[start:end]

        period_counts = Counter(
            a["cluster_id"]
            for a in period_articles
        )

        period_total = len(period_articles)

        for cluster_id, count in period_counts.items():

            result.append({

                "period": period + 1,

                "cluster_id": cluster_id,

                "articles": count,

                "share_percent": round(
                    count / period_total * 100, 2
                ) if period_total else 0

            })

    return result


# ============================================================
# 8. EXPORT
# ============================================================

def export_results(articles, summaries, sequence):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Cluster summary
    # --------------------------------------------------------

    summary_rows = []

    for item in summaries:

        summary_rows.append({

            "cluster_id": item["cluster_id"],

            "phenomenon": item["phenomenon"],

            "articles": item["articles"],

            "business_relevant": item["business_relevant"],

            "high_relevance": item["high_relevance"],

            "medium_relevance": item["medium_relevance"],

            "unique_topics": item["unique_topics"],

            "top_topics": " | ".join(
                f"{x} ({n})"
                for x, n in item["top_topics"]
            ),

            "financial_needs": " | ".join(
                f"{x} ({n})"
                for x, n in item["financial_needs"]
            ),

            "signals": " | ".join(
                f"{x} ({n})"
                for x, n in item["signals"]
            ),

            "segments": " | ".join(
                f"{x} ({n})"
                for x, n in item["segments"]
            )

        })

    df = pd.DataFrame(summary_rows)

    if not df.empty:
        df = df.sort_values(
            ["business_relevant", "articles"],
            ascending=False
        )

    df.to_csv(
        OUTPUT_DIR / "phenomena_summary.csv",
        index=False,
        encoding="utf-8-sig",
        sep=";"
    )

    # --------------------------------------------------------
    # All original phenomena
    # --------------------------------------------------------

    detail_rows = []

    for item in summaries:

        for phenomenon, count in item["top_phenomena"]:

            detail_rows.append({

                "cluster_id": item["cluster_id"],

                "representative": item["phenomenon"],

                "original_phenomenon": phenomenon,

                "articles": count

            })

    pd.DataFrame(detail_rows).to_csv(
        OUTPUT_DIR / "phenomena_details.csv",
        index=False,
        encoding="utf-8-sig",
        sep=";"
    )

    # --------------------------------------------------------
    # Sequence dynamics
    # --------------------------------------------------------

    pd.DataFrame(sequence).to_csv(
        OUTPUT_DIR / "sequence_dynamics.csv",
        index=False,
        encoding="utf-8-sig",
        sep=";"
    )

    # --------------------------------------------------------
    # Article-level assignments
    # --------------------------------------------------------

    article_rows = []

    for article in articles:

        article_rows.append({

            "id": article.get("id"),

            "topic": article.get("topic"),

            "phenomenon": article.get("phenomenon"),

            "cluster_id": article.get("cluster_id"),

            "business_relevance": article.get("business_relevance"),

            "segment": article.get("segment"),

            "signal_type": article.get("signal_type"),

            "financial_need": article.get("financial_need"),

            "evidence": article.get("evidence")

        })

    pd.DataFrame(article_rows).to_csv(
        OUTPUT_DIR / "article_assignments.csv",
        index=False,
        encoding="utf-8-sig",
        sep=";"
    )

    # --------------------------------------------------------
    # Full JSON
    # --------------------------------------------------------

    with (OUTPUT_DIR / "clusters.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            summaries,
            f,
            ensure_ascii=False,
            indent=2
        )

    # --------------------------------------------------------
    # Human-readable report
    # --------------------------------------------------------

    report = []

    report.append("# Анализ бизнес-явлений\n")

    report.append(
        f"Всего статей: {len(articles)}\n"
    )

    report.append(
        f"Выделено групп: {len(summaries)}\n"
    )

    report.append(
        f"Порог сходства: {SIMILARITY_THRESHOLD}\n"
    )

    report.append(
        "Примечание: группы представляют кандидатов на "
        "семантическое объединение и требуют проверки.\n"
    )

    for item in summaries:

        report.append(
            f"\n## Группа {item['cluster_id']}: "
            f"{item['phenomenon']}\n"
        )

        report.append(
            f"- Всего статей: {item['articles']}"
        )

        report.append(
            f"- Релевантных бизнесу: "
            f"{item['business_relevant']}"
        )

        report.append(
            f"- Высокая релевантность: "
            f"{item['high_relevance']}"
        )

        report.append(
            f"- Средняя релевантность: "
            f"{item['medium_relevance']}"
        )

        report.append("\n**Другие формулировки:**")

        for phenomenon, count in item["top_phenomena"]:

            report.append(
                f"- {phenomenon} ({count})"
            )

        report.append("\n**Финансовые потребности:**")

        for value, count in item["financial_needs"]:

            report.append(
                f"- {value}: {count}"
            )

        report.append("\n**Типы сигналов:**")

        for value, count in item["signals"]:

            report.append(
                f"- {value}: {count}"
            )

        report.append("\n**Сегменты:**")

        for value, count in item["segments"]:

            report.append(
                f"- {value}: {count}"
            )

    report.append(
        "\n## Ограничения\n"
        "- Частота публикаций не равна распространённости практики "
        "среди МСП.\n"
        "- Последовательность строк не является календарной "
        "динамикой.\n"
        "- Семантические группы требуют ручной проверки.\n"
        "- Единичное упоминание может быть как ранним сигналом, "
        "так и нерелевантной новостью.\n"
    )

    (OUTPUT_DIR / "report.md").write_text(
        "\n".join(report),
        encoding="utf-8"
    )


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("Загрузка размеченных статей...")

    articles = load_articles()

    if not articles:
        print("Нет данных для анализа.")
        return

    print(f"Загружено: {len(articles)}")

    print("Подготовка текстов...")

    documents = prepare_documents(articles)

    print("Построение TF-IDF и матрицы сходства...")

    similarity = build_similarity_matrix(documents)

    print("Кластеризация явлений...")

    clusters = cluster_articles(similarity)

    print(f"Выделено групп: {len(clusters)}")

    print("Расчет характеристик групп...")

    summaries = []

    for cluster_id, members in enumerate(clusters, start=1):

        item = aggregate_cluster(
            cluster_id,
            members,
            articles,
            similarity
        )

        summaries.append(item)

        for index in members:
            articles[index]["cluster_id"] = cluster_id

    print("Анализ последовательности...")

    sequence = analyze_sequence(clusters, articles)

    print("Сохранение результатов...")

    export_results(
        articles,
        summaries,
        sequence
    )

    print("\nТОП-15 ПОВТОРЯЮЩИХСЯ ЯВЛЕНИЙ\n")

    for item in sorted(
        summaries,
        key=lambda x: x["business_relevant"],
        reverse=True
    )[:15]:

        print(
            f"\n{item['phenomenon']}\n"
            f"Статей: {item['articles']}; "
            f"релевантных бизнесу: {item['business_relevant']}"
        )

    print("\nГотово!")
    print(f"Результаты: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
