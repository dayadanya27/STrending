#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Сборщик публикаций из бизнес-разделов СМИ.
Собирает ссылки из RSS, sitemap и страниц разделов, извлекает дату/заголовок/текст,
сохраняет отдельный JSON по каждому источнику и общий all_articles.json.

Установка:
    pip install requests beautifulsoup4 python-dateutil

Запуск:
    python business_parser.py
    python business_parser.py --months 3
    python business_parser.py --months 6 --max-pages 50
    python business_parser.py --only rbc_business,kommersant

Важно:
У сайтов разные HTML-шаблоны и ограничения на автоматические запросы. Скрипт
использует несколько универсальных способов обнаружения статей, но не гарантирует
доступность каждого сайта: часть ресурсов может отдавать CAPTCHA/403 или загружать
список публикаций JavaScript-ом. Такие случаи отмечаются в логе.
"""

import argparse
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag, parse_qsl, urlencode, urlunparse

import requests
from bs4 import BeautifulSoup
from dateutil import parser as date_parser


# ---------------------------------------------------------------------
# ИСТОЧНИКИ
# ---------------------------------------------------------------------

SOURCES = {
    # "habr_business": "https://business.habr.com/ru/",
    # "rbc_business": "https://www.rbc.ru/rubric/business",
    # "kommersant_business": "https://www.kommersant.ru/rubric/3",
    # "vedomosti_business": "https://www.vedomosti.ru/business",
    # "vedomosti_economics": "https://www.vedomosti.ru/economics",
    # "vedomosti_finance": "https://www.vedomosti.ru/finance",
    "tass_msp": "https://tass.ru/msp",
    # "ria_economy": "https://ria.ru/economy/",
    # "net4office": "https://www.net4office.ru/news.php",
}

# Параметры можно менять под конкретный сайт.
REQUEST_TIMEOUT = 25
REQUEST_DELAY = 1.0
MAX_PAGES_DEFAULT = 35
MAX_ARTICLES_DEFAULT = 700
MIN_TEXT_LENGTH = 250
OUTPUT_DIR = Path("articles")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
}

session = requests.Session()
session.headers.update(HEADERS)


# ---------------------------------------------------------------------
# ОБЩИЕ ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ---------------------------------------------------------------------

def clean_url(url):
    """Убирает якорь и типовые рекламные параметры."""
    url = urldefrag(url)[0]
    parsed = urlparse(url)
    query = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.lower().startswith("utm_")
        and k.lower() not in {"yclid", "gclid", "fbclid"}
    ]
    return urlunparse((
        parsed.scheme, parsed.netloc, parsed.path.rstrip("/"),
        parsed.params, urlencode(query), ""
    ))


def get_page(url):
    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        # Не пытаемся обрабатывать явно не-HTML ответы как страницы.
        ctype = response.headers.get("Content-Type", "").lower()
        if "text/html" not in ctype and "application/xhtml" not in ctype:
            return response
        if not response.encoding or response.encoding.lower() == "iso-8859-1":
            response.encoding = response.apparent_encoding
        return response
    except requests.RequestException as exc:
        print(f"    [HTTP ERROR] {url} — {exc}")
        return None


def parse_datetime(value):
    if not value:
        return None
    try:
        dt = date_parser.parse(str(value))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        return None


def in_period(dt, date_from, date_to):
    return bool(dt and date_from <= dt <= date_to)


def is_same_host(url, host):
    return urlparse(url).netloc.lower().removeprefix("www.") == host.lower().removeprefix("www.")


def canonical_host(url):
    return urlparse(url).netloc.lower().removeprefix("www.")


def safe_name(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_")


def article_hash(url):
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------
# ДАТЫ И МЕТАДАННЫЕ
# ---------------------------------------------------------------------

def walk_jsonld(obj):
    """Рекурсивно перебирает объекты JSON-LD."""
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from walk_jsonld(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from walk_jsonld(value)


def extract_metadata(soup):
    title = ""
    for selector in [
        ("meta", {"property": "og:title"}, "content"),
        ("meta", {"name": "twitter:title"}, "content"),
    ]:
        tag = soup.find(selector[0], attrs=selector[1])
        if tag and tag.get(selector[2]):
            title = tag.get(selector[2]).strip()
            break
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(" ", strip=True) if h1 else (
            soup.title.get_text(" ", strip=True) if soup.title else ""
        )

    published = None
    date_selectors = [
        ("meta", {"property": "article:published_time"}, "content"),
        ("meta", {"property": "og:published_time"}, "content"),
        ("meta", {"name": "date"}, "content"),
        ("meta", {"name": "pubdate"}, "content"),
        ("meta", {"name": "publish_date"}, "content"),
        ("meta", {"itemprop": "datePublished"}, "content"),
        ("time", {"itemprop": "datePublished"}, "datetime"),
        ("time", {}, "datetime"),
    ]
    for tag_name, attrs, field in date_selectors:
        tag = soup.find(tag_name, attrs=attrs)
        if tag:
            published = parse_datetime(tag.get(field))
            if published:
                break

    # JSON-LD часто надёжнее обычных meta-тегов.
    jsonld_objects = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            jsonld_objects.append(json.loads(raw))
        except (json.JSONDecodeError, TypeError):
            continue

    for root in jsonld_objects:
        for obj in walk_jsonld(root):
            if not title:
                title = str(obj.get("headline") or obj.get("name") or "").strip()
            if not published:
                published = parse_datetime(
                    obj.get("datePublished") or obj.get("dateCreated")
                )

    return title, published, jsonld_objects


# ---------------------------------------------------------------------
# RSS / SITEMAP
# ---------------------------------------------------------------------

def discover_feed_urls(section_url, soup=None):
    feeds = []
    if soup:
        for link in soup.find_all("link", href=True):
            typ = (link.get("type") or "").lower()
            rel = link.get("rel") or []
            if isinstance(rel, str):
                rel = [rel]
            if "alternate" in rel and ("rss" in typ or "atom" in typ or "xml" in typ):
                feeds.append(urljoin(section_url, link["href"]))

    parsed = urlparse(section_url)
    root = f"{parsed.scheme}://{parsed.netloc}"
    feeds.extend([
        urljoin(section_url, "rss/"),
        root + "/rss",
        root + "/rss.xml",
        root + "/feed/",
        root + "/feed.xml",
        root + "/sitemap.xml",
    ])
    return list(dict.fromkeys(feeds))


def parse_feed(feed_url, date_from, date_to):
    response = get_page(feed_url)
    if not response:
        return []
    content = response.content
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return []

    entries = []
    # RSS 2.0 и Atom.
    for item in root.iter():
        tag = item.tag.split("}")[-1].lower()
        if tag not in {"item", "entry"}:
            continue

        values = {}
        for child in list(item):
            key = child.tag.split("}")[-1].lower()
            values[key] = child

        title_el = values.get("title")
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""

        link = ""
        link_el = values.get("link")
        if link_el is not None:
            link = link_el.attrib.get("href") or (link_el.text or "").strip()

        date_value = ""
        for key in ("pubdate", "published", "updated", "date"):
            if key in values:
                date_value = "".join(values[key].itertext()).strip()
                if date_value:
                    break
        dt = parse_datetime(date_value)
        if link and in_period(dt, date_from, date_to):
            entries.append((clean_url(urljoin(feed_url, link)), title, dt))

    return entries


def discover_sitemaps(section_url):
    parsed = urlparse(section_url)
    root = f"{parsed.scheme}://{parsed.netloc}"
    candidates = [root + "/sitemap.xml", root + "/sitemap_index.xml", root + "/sitemap-index.xml"]
    robots = get_page(root + "/robots.txt")
    if robots:
        for line in robots.text.splitlines():
            if line.lower().startswith("sitemap:"):
                candidates.insert(0, line.split(":", 1)[1].strip())
    return list(dict.fromkeys(candidates))


def read_sitemap(url, seen=None, limit=30):
    if seen is None:
        seen = set()
    if url in seen or len(seen) >= limit:
        return []
    seen.add(url)

    response = get_page(url)
    if not response:
        return []
    try:
        root = ET.fromstring(response.content)
    except ET.ParseError:
        return []

    found = []
    for element in root.iter():
        tag = element.tag.split("}")[-1].lower()
        if tag == "url":
            loc = next(
                (child.text.strip() for child in element
                 if child.tag.split("}")[-1].lower() == "loc" and child.text),
                None
            )
            lastmod = next(
                (child.text.strip() for child in element
                 if child.tag.split("}")[-1].lower() == "lastmod" and child.text),
                None
            )
            if loc:
                found.append((clean_url(loc), parse_datetime(lastmod)))
        elif tag == "sitemap":
            loc = next(
                (child.text.strip() for child in element
                 if child.tag.split("}")[-1].lower() == "loc" and child.text),
                None
            )
            if loc:
                found.extend(read_sitemap(loc, seen, limit))
    return found


# ---------------------------------------------------------------------
# СТРАНИЦЫ РАЗДЕЛОВ И ССЫЛКИ НА СТАТЬИ
# ---------------------------------------------------------------------

EXCLUDED_PATH_PARTS = (
    "/tag/", "/tags/", "/author/", "/authors/", "/search",
    "/login", "/register", "/about", "/privacy", "/subscribe",
    "/comments", "/video/", "/photo/", "/gallery/", "/company/",
    "/users/", "/user/", "/page/"
)


def looks_like_article_url(url, section_url):
    parsed = urlparse(url)
    path = parsed.path.lower()
    if not path or path == "/":
        return False
    if any(part in path for part in EXCLUDED_PATH_PARTS):
        return False
    if path.endswith((".jpg", ".jpeg", ".png", ".pdf", ".xml", ".mp4")):
        return False

    # Не берём корень домена и очевидные служебные URL.
    section_path = urlparse(section_url).path.rstrip("/")
    if path.rstrip("/") == section_path:
        return False
    if path.rstrip("/") in {"", "/business", "/economics", "/finance", "/msp"}:
        return False

    # Большинство новостных материалов имеют более глубокий URL или числовой ID.
    segments = [x for x in path.split("/") if x]
    has_id = bool(re.search(r"\d{5,}", path))
    return len(segments) >= 2 or has_id


def extract_links_from_section(url, section_url):
    response = get_page(url)
    if not response:
        return set(), set()
    soup = BeautifulSoup(response.text, "html.parser")
    host = canonical_host(section_url)
    article_links, next_pages = set(), set()

    for a in soup.find_all("a", href=True):
        target = clean_url(urljoin(url, a["href"]))
        if urlparse(target).scheme not in {"http", "https"}:
            continue
        if not is_same_host(target, host) or target == clean_url(url):
            continue

        rel = a.get("rel") or []
        if isinstance(rel, str):
            rel = [rel]
        text = a.get_text(" ", strip=True).lower()
        path = urlparse(target).path.lower()

        is_next = (
            "next" in rel
            or a.get("aria-label", "").lower() in {"next", "следующая страница"}
            or any(x in text for x in ("следующая", "старше", "далее", "next", "показать ещё", "показать еще"))
            or bool(re.search(r"/page/\d+/?$", path))
            or bool(re.search(r"[?&](page|p)=\d+", target))
        )
        if is_next:
            next_pages.add(target)
            continue

        # Ссылка из карточки публикации обычно содержит заголовок.
        if looks_like_article_url(target, section_url):
            if a.find(["h2", "h3"]) or len(text) > 20 or a.get("title"):
                article_links.add(target)

    # Некоторые сайты размечают карточки как article без подходящих ссылок-заголовков.
    for card in soup.find_all(["article"]):
        for a in card.find_all("a", href=True):
            target = clean_url(urljoin(url, a["href"]))
            if is_same_host(target, host) and looks_like_article_url(target, section_url):
                article_links.add(target)

    return article_links, next_pages


def collect_candidate_urls(section_url, date_from, date_to, max_pages, max_articles):
    host = canonical_host(section_url)
    candidates = {}  # url -> (title, date)
    section_response = get_page(section_url)
    section_soup = BeautifulSoup(section_response.text, "html.parser") if section_response else None

    # 1. RSS/Atom: обычно это самый чистый список публикаций.
    for feed_url in discover_feed_urls(section_url, section_soup):
        if feed_url.endswith("sitemap.xml"):
            continue
        entries = parse_feed(feed_url, date_from, date_to)
        for url, title, dt in entries:
            if is_same_host(url, host):
                candidates[url] = (title, dt)
        if entries:
            print(f"    [RSS] {feed_url}: {len(entries)} публикаций")

    # 2. Sitemap: используем только URL, относящиеся к разделу по пути.
    # Не подмешиваем весь сайт, если sitemap общий.
    sitemap_entries = []
    for sitemap_url in discover_sitemaps(section_url):
        sitemap_entries.extend(read_sitemap(sitemap_url))

    section_path = urlparse(section_url).path.rstrip("/").lower()
    sitemap_added = 0
    for url, lastmod in sitemap_entries:
        if not is_same_host(url, host):
            continue
        path = urlparse(url).path.lower()
        path_matches = (
            section_path and (
                path.startswith(section_path + "/")
                or path == section_path
            )
        )
        recent_by_lastmod = lastmod and in_period(lastmod, date_from, date_to)
        # Для коротких рубрик вроде /business или /msp используем путь как фильтр.
        if path_matches and (not lastmod or recent_by_lastmod):
            if looks_like_article_url(url, section_url):
                candidates.setdefault(url, ("", lastmod))
                sitemap_added += 1
    if sitemap_added:
        print(f"    [SITEMAP] Добавлено URL раздела: {sitemap_added}")

    # 3. Обход страниц самого раздела и найденной пагинации.
    queue = [section_url]
    visited_pages = set()
    while queue and len(visited_pages) < max_pages and len(candidates) < max_articles:
        page_url = queue.pop(0)
        if page_url in visited_pages:
            continue
        visited_pages.add(page_url)
        print(f"    [SECTION] страница {len(visited_pages)}/{max_pages}: {page_url}")
        links, next_pages = extract_links_from_section(page_url, section_url)
        for link in links:
            candidates.setdefault(link, ("", None))
        for nxt in next_pages:
            if nxt not in visited_pages and nxt not in queue:
                queue.append(nxt)
        time.sleep(REQUEST_DELAY)

    # Ограничиваем объём, сохраняя известные даты в приоритете.
    items = list(candidates.items())
    items.sort(key=lambda x: x[1][1] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return items[:max_articles]


# ---------------------------------------------------------------------
# ИЗВЛЕЧЕНИЕ ТЕКСТА СТАТЬИ
# ---------------------------------------------------------------------

def extract_jsonld_body(jsonld_objects):
    for root in jsonld_objects:
        for obj in walk_jsonld(root):
            body = obj.get("articleBody") or obj.get("text")
            if isinstance(body, str) and len(body.strip()) > MIN_TEXT_LENGTH:
                return body.strip()
    return ""


def extract_main_text(soup, jsonld_objects):
    # JSON-LD articleBody часто содержит уже чистый текст.
    jsonld_body = extract_jsonld_body(jsonld_objects)
    if len(jsonld_body) >= MIN_TEXT_LENGTH:
        return jsonld_body

    # Удаляем блоки, которые почти всегда являются навигацией/мусором.
    for element in soup.find_all([
        "script", "style", "noscript", "svg", "nav", "footer",
        "header", "aside", "form", "button"
    ]):
        element.decompose()

    for element in soup.find_all(attrs={"aria-hidden": "true"}):
        element.decompose()

    candidates = []
    for selector in ["article", '[itemprop="articleBody"]', "main"]:
        for node in soup.select(selector):
            text = node.get_text("\n", strip=True)
            if len(text) > MIN_TEXT_LENGTH:
                candidates.append(text)

    # Если семантических контейнеров нет — выбираем наиболее содержательный div.
    if not candidates:
        for node in soup.find_all(["div", "section"]):
            text = node.get_text("\n", strip=True)
            if len(text) > MIN_TEXT_LENGTH:
                candidates.append(text)

    if not candidates:
        node = soup.body or soup
        candidates = [node.get_text("\n", strip=True)]

    text = max(candidates, key=len)
    lines = []
    previous = None
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line or line == previous:
            continue
        # Убираем короткие повторяющиеся элементы меню/кнопок.
        if len(line) <= 2:
            continue
        lines.append(line)
        previous = line
    return "\n".join(lines)


def extract_article(url, source, date_from, date_to, feed_title="", feed_date=None):
    response = get_page(url)
    if not response:
        return None

    soup = BeautifulSoup(response.text, "html.parser")
    title, published_at, jsonld_objects = extract_metadata(soup)
    title = title or feed_title
    published_at = published_at or feed_date

    if not in_period(published_at, date_from, date_to):
        return None

    text = extract_main_text(soup, jsonld_objects)
    if len(text) < MIN_TEXT_LENGTH:
        print("      [SKIP] мало текста")
        return None

    return {
        "id": article_hash(url),
        "source": source,
        "title": title,
        "date": published_at.isoformat(),
        "url": url,
        "text": text,
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------
# ЗАПУСК
# ---------------------------------------------------------------------

def main():
    global REQUEST_DELAY
    parser = argparse.ArgumentParser(
        description="Сбор публикаций из бизнес-разделов СМИ в JSON"
    )
    parser.add_argument("--months", type=int, default=3, help="Период в месяцах (по умолчанию 3)")
    parser.add_argument("--max-pages", type=int, default=MAX_PAGES_DEFAULT, help="Максимум страниц раздела на источник")
    parser.add_argument("--max-articles", type=int, default=MAX_ARTICLES_DEFAULT, help="Максимум URL статей на источник")
    parser.add_argument("--delay", type=float, default=REQUEST_DELAY, help="Пауза между запросами в секундах")
    parser.add_argument("--only", default="", help="Список источников через запятую, например rbc_business,tass_msp")
    parser.add_argument("--out", default=str(OUTPUT_DIR), help="Папка для JSON")
    args = parser.parse_args()

    REQUEST_DELAY = max(0.0, args.delay)

    selected = SOURCES
    if args.only:
        names = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = [x for x in names if x not in SOURCES]
        if unknown:
            parser.error("Неизвестные источники: " + ", ".join(unknown))
        selected = {name: SOURCES[name] for name in names}

    date_to = datetime.now(timezone.utc)
    date_from = date_to - timedelta(days=args.months * 30)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_articles = []
    all_seen = set()

    print(f"Период: {date_from.date()} — {date_to.date()}")
    print(f"Источников: {len(selected)}")

    for source, section_url in selected.items():
        print(f"\n{'=' * 68}\nИсточник: {source}\nРаздел: {section_url}")
        candidates = collect_candidate_urls(
            section_url, date_from, date_to, args.max_pages, args.max_articles
        )
        print(f"    Кандидатов на проверку: {len(candidates)}")

        articles = []
        for i, (url, (feed_title, feed_date)) in enumerate(candidates, start=1):
            print(f"    [ARTICLE] {i}/{len(candidates)} {url}")
            article = extract_article(
                url, source, date_from, date_to, feed_title, feed_date
            )
            if article:
                # Дедупликация по URL и по совпадению заголовка+даты внутри источника.
                key = (article["title"].lower().strip(), article["date"][:10])
                if article["url"] not in {x["url"] for x in articles} and key not in {
                    (x["title"].lower().strip(), x["date"][:10]) for x in articles
                }:
                    articles.append(article)
                    print(f"      + {article['title'][:110]}")
            time.sleep(REQUEST_DELAY)

        filename = f"{safe_name(source)}_{date_from.date()}_{date_to.date()}.json"
        filepath = output_dir / filename
        with filepath.open("w", encoding="utf-8") as file:
            json.dump(articles, file, ensure_ascii=False, indent=2)

        print(f"Итого {source}: {len(articles)} статей → {filepath}")

        for article in articles:
            # Между разделами одного сайта одна статья может встретиться повторно.
            if article["url"] not in all_seen:
                all_seen.add(article["url"])
                all_articles.append(article)

    combined_path = output_dir / "all_articles.json"
    with combined_path.open("w", encoding="utf-8") as file:
        json.dump(all_articles, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 68)
    print(f"Всего уникальных статей: {len(all_articles)}")
    print(f"Общий файл: {combined_path.resolve()}")


if __name__ == "__main__":
    main()
