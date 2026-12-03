
import os
import re
import json
import csv
import time
import argparse
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

import requests


# ============================================================
# CONFIG
# ============================================================


MODEL = "gemini-3.1-flash-lite"
API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    + MODEL + ":generateContent"
)

BATCH_SIZE = 4
MAX_TEXT_CHARS = 6000
OUTPUT_DIR = Path("analysis_results")

API_KEY = os.getenv("GEMINI_API_KEY")


# ============================================================
# GEMINI API
# ============================================================


def call_llm(prompt, retries=6):

    if not API_KEY:
        raise RuntimeError(
            "Не задан GEMINI_API_KEY. "
            "Установи его в переменных окружения."
        )

    headers = {
        "x-goog-api-key": API_KEY,
        "Content-Type": "application/json"
    }

    payload = {
        "contents": [{
            "role": "user",
            "parts": [{"text": prompt}]
        }],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "maxOutputTokens": 8192
        }
    }

    for attempt in range(retries):

        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=120
            )

            # Временные ошибки API
            if response.status_code == 429 or response.status_code >= 500:

                if attempt == retries - 1:
                    raise RuntimeError(
                        f"Gemini API: HTTP {response.status_code}. "
                        f"Все {retries} попыток исчерпаны. "
                        f"Ответ сервера: {response.text[:2000]}"
                    )

                wait = min(60, 2 ** attempt * 3)

                print(
                    f"API: ошибка {response.status_code}. "
                    f"Попытка {attempt + 1}/{retries}. "
                    f"Жду {wait} сек."
                )

                time.sleep(wait)
                continue

            # Остальные HTTP-ошибки
            if response.status_code >= 400:
                raise RuntimeError(
                    f"Gemini API HTTP {response.status_code}: "
                    f"{response.text[:2000]}"
                )

            data = response.json()

            # Проверяем наличие кандидатов
            candidates = data.get("candidates") or []

            if not candidates:
                raise ValueError(
                    "Gemini вернула ответ без candidates: "
                    + str(data)[:2000]
                )

            candidate = candidates[0]
            content = candidate.get("content") or {}
            parts = content.get("parts") or []

            text_parts = [
                part["text"]
                for part in parts
                if isinstance(part, dict) and part.get("text")
            ]

            if not text_parts:
                raise ValueError(
                    "Gemini не вернула текст. "
                    f"Finish reason: {candidate.get('finishReason')}. "
                    f"Ответ: {str(data)[:2000]}"
                )

            text = "\n".join(text_parts).strip()

            # Убираем возможные Markdown-ограждения
            text = re.sub(r"^```json\s*", "", text)
            text = re.sub(r"\s*```$", "", text)

            result = json.loads(text)

            if not isinstance(result, dict):
                raise ValueError(
                    f"Ожидался JSON-объект, получено: {type(result).__name__}"
                )

            if not isinstance(result.get("items"), list):
                raise ValueError(
                    "В JSON отсутствует корректный список items"
                )

            return result

        except RuntimeError:
            raise

        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError
        ) as error:

            if attempt == retries - 1:
                raise RuntimeError(
                    f"Не удалось получить корректный ответ от Gemini "
                    f"за {retries} попыток: {error}"
                ) from error

            wait = min(60, 2 ** attempt * 3)

            print(
                f"Ошибка: {error}. "
                f"Попытка {attempt + 1}/{retries}. "
                f"Повтор через {wait} сек."
            )

            time.sleep(wait)

    # Защитная проверка: сюда выполнение доходить не должно
    raise RuntimeError("Gemini: исчерпаны все попытки.")



# ============================================================
# INPUT
# ============================================================

def load_articles(input_file=None):
    folder = Path("articles")

    # Собираем JSON-файлы, кроме общего пустого файла
    files = [
        f for f in folder.glob("*.json")
        if f.name != "all_articles.json"
        and "tass_msp" not in f.name
    ]

    all_articles = []
    seen_urls = set()

    print(f"Найдено файлов: {len(files)}")

    for file in files:
        try:
            if file.stat().st_size == 0:
                print(f"Пропускаю пустой файл: {file.name}")
                continue

            with file.open("r", encoding="utf-8") as f:
                data = json.load(f)

            # Поддерживаем список статей или одиночный объект
            if isinstance(data, dict):
                if "articles" in data:
                    data = data["articles"]
                elif "items" in data:
                    data = data["items"]
                else:
                    data = [data]

            if not isinstance(data, list):
                print(f"Неизвестный формат: {file.name}")
                continue

            count_before = len(all_articles)

            for article in data:
                if not isinstance(article, dict):
                    continue

                url = article.get("url")

                if not url or url in seen_urls:
                    continue

                if not article.get("title") or not article.get("text"):
                    continue

                seen_urls.add(url)
                all_articles.append(article)

            print(
                f"{file.name}: "
                f"+{len(all_articles) - count_before} статей"
            )

        except Exception as e:
            print(f"Ошибка чтения {file.name}: {e}")

    print(f"\nВсего загружено уникальных статей: {len(all_articles)}")

    return all_articles


# ============================================================
# CHECKPOINT
# ============================================================

def load_checkpoint(path):

    results = {}

    if not path.exists():
        return results

    with open(path, encoding="utf-8") as file:
        for line in file:
            try:
                item = json.loads(line)
                results[item["id"]] = item
            except (json.JSONDecodeError, KeyError):
                continue

    return results


def save_checkpoint(path, items):

    with open(path, "a", encoding="utf-8") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


# ============================================================
# STAGE 1: ARTICLE CLASSIFICATION
# ============================================================

def classify_batch(batch):

    articles_text = []

    for article in batch:

        articles_text.append({
            "id": article["id"],
            "source": article["source"],
            "date": article["date"],
            "title": article["title"],
            "text": article["text"]
        })

    prompt = f"""
Ты аналитик, изучающий возникающие тенденции в малом бизнесе.

Твоя задача — разметить каждую публикацию.
Не выдумывай факты и не делай выводов, которых нет в тексте.

Особенно важно выявлять явления, которые могут затрагивать
малый и средний бизнес, предпринимателей и индивидуальных
предпринимателей.

Для каждой статьи определи:

1. topic:
   Краткое название конкретной темы.
   Используй содержательные формулировки, а не общие слова.
   Например: "Рост расходов на персонал",
   "Переход малого бизнеса на маркетплейсы".

2. phenomenon:
   Что именно происходит или обсуждается.

3. business_relevance:
   Одно из значений:
   high — непосредственно касается малого бизнеса;
   medium — касается бизнеса в целом, включая потенциально МСП;
   low — косвенная связь;
   none — практически не относится к бизнесу.

4. segment:
   Сегмент бизнеса: розница, услуги, производство,
   общепит, e-commerce, ИП, микробизнес и т. п.
   Если определить нельзя, напиши "не определён".

5. signal_type:
   Один из типов:
   new_practice — новая практика;
   growing_demand — рост спроса;
   cost_pressure — рост расходов;
   regulation — регулирование;
   technology — технологии и автоматизация;
   business_problem — проблема предпринимателей;
   market_change — изменение рынка;
   opportunity — новая возможность;
   other — другое.

6. financial_need:
   Возможная финансовая потребность:
   кредитование, оборотный капитал, эквайринг, платежи,
   расчётный счёт, факторинг, валютные операции,
   зарплатные проекты, страхование, налоговые сервисы,
   другое или неизвестно.

7. evidence:
   Краткий фрагмент или пересказ конкретного свидетельства
   из статьи, на котором основана разметка.

Верни СТРОГО JSON следующего вида:

{{
  "items": [
    {{
      "id": "ID статьи",
      "topic": "...",
      "phenomenon": "...",
      "business_relevance": "high",
      "segment": "...",
      "signal_type": "...",
      "financial_need": "...",
      "evidence": "..."
    }}
  ]
}}

Не пропускай статьи. Сохраняй исходные ID.

Статьи:
{json.dumps(articles_text, ensure_ascii=False)}
"""

    result = call_llm(prompt)

    if not isinstance(result, dict):
        raise RuntimeError("Gemini вернула результат неправильного типа.")

    items = result.get("items")

    if not isinstance(items, list):
        raise RuntimeError("Gemini не вернула список items.")

    return items


def classify_all(articles, checkpoint_path):

    completed = load_checkpoint(checkpoint_path)

    remaining = [
        a for a in articles
        if a["id"] not in completed
    ]

    print(f"Уже размечено: {len(completed)}")
    print(f"Осталось: {len(remaining)}")

    for start in range(0, len(remaining), BATCH_SIZE):

        batch = remaining[start:start + BATCH_SIZE]

        print(
            f"\nРазметка: "
            f"{min(start + BATCH_SIZE, len(remaining))}"
            f"/{len(remaining)}"
        )

        try:
            results = classify_batch(batch)

            valid_ids = {a["id"] for a in batch}
            results = [
                x for x in results
                if x.get("id") in valid_ids
            ]

            # Если модель не вернула некоторые статьи,
            # повторяем запрос для пропущенных.
            returned = {x["id"] for x in results}
            missing = [
                a for a in batch
                if a["id"] not in returned
            ]

            if missing:
                print(f"Не получена разметка для {len(missing)} статей.")
                results += classify_batch(missing)

            valid_results = [
                x for x in results
                if x.get("id") in valid_ids
            ]

            save_checkpoint(checkpoint_path, valid_results)

            time.sleep(2)

        except Exception as error:
            print("\nОШИБКА GEMINI API:")
            print(repr(error))
            raise

    return load_checkpoint(checkpoint_path)


# ============================================================
# STAGE 2: TOPIC CONSOLIDATION
# ============================================================

def normalize(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())


def consolidate_topics(classifications):

    topic_info = defaultdict(list)

    for item in classifications.values():

        topic = item.get("topic", "").strip()

        if topic:
            topic_info[topic].append(item)

    labels = []

    for topic, items in topic_info.items():

        examples = list(dict.fromkeys(
            x.get("phenomenon", "")
            for x in items if x.get("phenomenon")
        ))[:3]

        labels.append({
            "topic": topic,
            "count": len(items),
            "examples": examples
        })

    labels.sort(key=lambda x: x["count"], reverse=True)

    # Ограничиваем размер запроса.
    labels_for_llm = labels[:120]

    prompt = f"""
Ты исследователь экономических и бизнес-трендов.

Ниже приведены темы, выделенные при анализе публикаций.
Некоторые темы похожи и могут описывать одно явление.

Объедини действительно близкие темы в более широкие категории.

Не объединяй разные явления только потому, что они относятся
к одной отрасли или имеют общую финансовую составляющую.

Например, рост расходов на персонал и дефицит кадров
могут быть связаны, но не обязательно должны быть одной темой.

Для каждой итоговой темы укажи:
- name: короткое название;
- aliases: точные исходные названия тем, которые объединены.

Не теряй исходные названия. Каждая исходная тема должна
войти ровно в одну итоговую категорию.

Верни JSON:

{{
  "topics": [
    {{
      "name": "Название категории",
      "aliases": ["Исходная тема 1", "Исходная тема 2"]
    }}
  ]
}}

Темы:
{json.dumps(labels_for_llm, ensure_ascii=False)}
"""

    result = call_llm(prompt)

    mapping = {}

    for group in result.get("topics", []):

        canonical = group.get("name", "").strip()

        if not canonical:
            continue

        for alias in group.get("aliases", []):
            mapping[normalize(alias)] = canonical

    # Если модель не включила тему, оставляем её отдельно.
    for item in labels:
        mapping.setdefault(
            normalize(item["topic"]),
            item["topic"]
        )

    return mapping


# ============================================================
# STAGE 3: STATISTICS
# ============================================================

def parse_month(value):

    if not value:
        return None

    try:
        dt = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
        return dt.strftime("%Y-%m")
    except (ValueError, TypeError):
        return None


def build_statistics(articles, classifications, mapping):

    article_map = {a["id"]: a for a in articles}

    monthly = defaultdict(Counter)
    monthly_smb = defaultdict(Counter)

    total_monthly = Counter()
    smb_monthly = Counter()

    topic_total = Counter()
    topic_smb = Counter()

    enriched = []

    for uid, item in classifications.items():

        article = article_map.get(uid)

        if not article:
            continue

        topic = item.get("topic", "Без темы")
        canonical = mapping.get(normalize(topic), topic)

        month = parse_month(article.get("date"))

        relevance = item.get("business_relevance", "low")
        is_smb = relevance in ("high", "medium")

        record = {
            **article,
            **item,
            "canonical_topic": canonical,
            "is_smb_relevant": is_smb
        }

        enriched.append(record)

        topic_total[canonical] += 1
        total_monthly[month] += 1

        if is_smb:
            topic_smb[canonical] += 1
            smb_monthly[month] += 1

        if month:
            monthly[month][canonical] += 1

            if is_smb:
                monthly_smb[month][canonical] += 1

    months = sorted(
        m for m in total_monthly
        if m is not None
    )

    rows = []

    for month in months:

        for topic in topic_total:

            count = monthly[month][topic]
            smb_count = monthly_smb[month][topic]

            total = total_monthly[month]
            smb_total = smb_monthly[month]

            rows.append({
                "month": month,
                "topic": topic,
                "count": count,
                "share_all": count / total if total else 0,
                "smb_count": smb_count,
                "share_smb": (
                    smb_count / smb_total if smb_total else 0
                )
            })

    return enriched, rows, months, topic_total, topic_smb


# ============================================================
# STAGE 4: TREND RANKING
# ============================================================

def calculate_trends(rows, months, topic_total, topic_smb):

    data = defaultdict(dict)

    for row in rows:
        data[row["topic"]][row["month"]] = row

    trends = []

    for topic, monthly_data in data.items():

        values = [
            monthly_data.get(m, {}).get("share_smb", 0)
            for m in months
        ]

        if len(values) >= 4:
            previous = sum(values[-4:-2]) / 2
            recent = sum(values[-2:]) / 2
        elif len(values) >= 2:
            previous = values[0]
            recent = values[-1]
        else:
            previous = recent = values[0] if values else 0

        change = recent - previous

        trends.append({
            "topic": topic,
            "articles": topic_total[topic],
            "smb_articles": topic_smb[topic],
            "previous_share": previous,
            "recent_share": recent,
            "change_pp": change * 100,
            "monthly_shares": values
        })

    trends.sort(
        key=lambda x: (x["change_pp"], x["smb_articles"]),
        reverse=True
    )

    return trends


# ============================================================
# STAGE 5: LLM INTERPRETATION
# ============================================================

def interpret_trends(trends, enriched):

    samples = defaultdict(list)

    for item in enriched:

        topic = item["canonical_topic"]

        if len(samples[topic]) < 3:
            samples[topic].append({
                "title": item["title"],
                "source": item["source"],
                "date": item["date"],
                "phenomenon": item.get("phenomenon", ""),
                "evidence": item.get("evidence", "")
            })

    top = trends[:15]

    evidence = []

    for trend in top:
        evidence.append({
            "topic": trend["topic"],
            "articles": trend["articles"],
            "smb_articles": trend["smb_articles"],
            "previous_share_percent": round(
                trend["previous_share"] * 100, 2
            ),
            "recent_share_percent": round(
                trend["recent_share"] * 100, 2
            ),
            "change_percentage_points": round(
                trend["change_pp"], 2
            ),
            "examples": samples[trend["topic"]]
        })

    prompt = f"""
Ты аналитик банковского рынка, специализирующийся на малом бизнесе.

Тебе переданы результаты анализа публикаций за несколько месяцев.

Нужно интерпретировать наиболее интересные темы.

Для каждой темы объясни:

1. Что именно происходит.
2. Почему тема может быть интересна малому бизнесу.
3. Есть ли признаки нарастания интереса.
4. Какие финансовые потребности могут возникать.
5. Какие банковские продукты или сервисы могут быть полезны.
6. Какие дополнительные данные нужны, чтобы подтвердить,
   что явление действительно распространяется среди МСП.

Критически важно:

- Рост числа публикаций не равен росту распространённости явления.
- Не выдавай журналистские публикации за статистику бизнеса.
- Не утверждай, что предприниматели массово используют практику,
  если в данных есть только отдельные примеры.
- Учитывай количество источников и публикаций.
- Отделяй факты из статей от аналитических гипотез.
- Не называй тему трендом, если данных недостаточно.

Верни JSON:

{{
  "analysis": [
    {{
      "topic": "...",
      "description": "...",
      "smb_relevance": "...",
      "growth_interpretation": "...",
      "financial_implications": "...",
      "banking_opportunities": ["...", "..."],
      "validation_needed": ["...", "..."],
      "confidence": "high / medium / low"
    }}
  ]
}}

Данные:
{json.dumps(evidence, ensure_ascii=False)}
"""

    return call_llm(prompt).get("analysis", [])


# ============================================================
# OUTPUT
# ============================================================

def save_results(enriched, rows, trends, interpretations, mapping):

    OUTPUT_DIR.mkdir(exist_ok=True)

    with open(
        OUTPUT_DIR / "classified_articles.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(enriched, file, ensure_ascii=False, indent=2)

    with open(
        OUTPUT_DIR / "canonical_topics.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(mapping, file, ensure_ascii=False, indent=2)

    with open(
        OUTPUT_DIR / "topics_monthly.csv",
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        if rows:
            writer = csv.DictWriter(
                file,
                fieldnames=rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(rows)

    interpretation_map = {
        x["topic"]: x for x in interpretations
    }

    report = []

    report.append("# Анализ бизнес-трендов")
    report.append("")
    report.append(
        "Важно: динамика отражает публикационную активность "
        "в собранном корпусе, а не распространённость явления "
        "среди всех предпринимателей."
    )
    report.append("")
    report.append("## Рейтинг тем")
    report.append("")
    report.append(
        "| Тема | Статей | Связь с МСП | "
        "Изменение доли, п.п. |"
    )
    report.append("|---|---:|---:|---:|")

    for trend in trends:

        report.append(
            f"| {trend['topic']} "
            f"| {trend['articles']} "
            f"| {trend['smb_articles']} "
            f"| {trend['change_pp']:+.2f} |"
        )

    report.append("")
    report.append("## Интерпретация")
    report.append("")

    for trend in trends:

        analysis = interpretation_map.get(trend["topic"])

        if not analysis:
            continue

        report.append(f"### {trend['topic']}")
        report.append("")
        report.append(analysis.get("description", ""))
        report.append("")
        report.append(
            "**Связь с малым бизнесом:** "
            + analysis.get("smb_relevance", "")
        )
        report.append("")
        report.append(
            "**Динамика:** "
            + analysis.get("growth_interpretation", "")
        )
        report.append("")
        report.append(
            "**Финансовые последствия:** "
            + analysis.get("financial_implications", "")
        )
        report.append("")
        report.append("**Возможности для банка:**")

        for opportunity in analysis.get("banking_opportunities", []):
            report.append(f"- {opportunity}")

        report.append("")
        report.append("**Что нужно проверить:**")

        for validation in analysis.get("validation_needed", []):
            report.append(f"- {validation}")

        report.append("")
        report.append(
            f"**Уверенность модели:** {analysis.get('confidence', '')}"
        )
        report.append("")

    with open(
        OUTPUT_DIR / "report.md",
        "w", encoding="utf-8"
    ) as file:
        file.write("\n".join(report))

    with open(
        OUTPUT_DIR / "trends.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            trends, file, ensure_ascii=False, indent=2
        )

    with open(
        OUTPUT_DIR / "interpretations.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            interpretations, file, ensure_ascii=False, indent=2
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="articles/all_articles.json",
        help="Путь к общему JSON с публикациями"
    )

    args = parser.parse_args()

    if not API_KEY:
        raise SystemExit(
            "Не задан GEMINI_API_KEY. "
            "Установи ключ в PowerShell."
        )

    OUTPUT_DIR.mkdir(exist_ok=True)

    checkpoint_path = OUTPUT_DIR / "classifications.jsonl"

    print("Загружаю статьи...")
    articles = load_articles()

    print(f"Загружено статей: {len(articles)}")

    print("\nЭТАП 1. Разметка публикаций")
    classifications = classify_all(
        articles,
        checkpoint_path
    )

    if not classifications:
        raise SystemExit("Не удалось разметить ни одной статьи.")

    if len(classifications) < len(articles):
        print(
            "\nВНИМАНИЕ: размечены не все статьи. "
            "Отчёт будет построен по доступным результатам."
        )

    print("\nЭТАП 2. Объединение тем")
    mapping = consolidate_topics(classifications)

    print("\nЭТАП 3. Расчёт динамики")
    enriched, rows, months, topic_total, topic_smb = (
        build_statistics(
            articles,
            classifications,
            mapping
        )
    )

    trends = calculate_trends(
        rows,
        months,
        topic_total,
        topic_smb
    )

    print("\nЭТАП 4. Интерпретация трендов")
    interpretations = interpret_trends(
        trends,
        enriched
    )

    print("\nЭТАП 5. Сохранение результатов")
    save_results(
        enriched,
        rows,
        trends,
        interpretations,
        mapping
    )

    print("\nГотово!")
    print(f"Обработано статей: {len(enriched)}")
    print(f"Выделено тем: {len(topic_total)}")
    print(f"Период: {months[0] if months else '?'} — "
          f"{months[-1] if months else '?'}")
    print(f"Результаты: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
