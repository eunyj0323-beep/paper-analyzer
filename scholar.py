"""Find similar published research through OpenAlex (a free scholarly database, no key needed).

Results are real papers from OpenAlex, not AI-generated, so there are no made-up citations.
Only the search query (keywords or title) leaves the app; never the paper's full text.
"""

import requests

OPENALEX = "https://api.openalex.org/works"
# A generic client name — never the user's email (OpenAlex's "polite pool" asks for a mailto, but that
# would leak personal data, so we omit it and accept the normal shared rate limit).
HEADERS = {"User-Agent": "paper-analyzer (academic literature discovery tool)"}
SELECT = "title,publication_year,authorships,primary_location,cited_by_count,doi,id,abstract_inverted_index"
TIMEOUT = 20


class ScholarError(Exception):
    pass


def find_similar(query: str, limit: int = 25) -> list[dict]:
    """Return up to `limit` real papers related to `query`, ranked by OpenAlex relevance.

    Raises ScholarError on a network/HTTP problem so the caller can show a friendly message.
    """
    query = (query or "").strip()
    if not query:
        return []
    params = {"search": query, "per_page": min(limit, 50), "select": SELECT}
    try:
        response = requests.get(OPENALEX, params=params, headers=HEADERS, timeout=TIMEOUT)
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout as e:
        raise ScholarError("학술 데이터베이스(OpenAlex) 응답이 너무 오래 걸렸습니다. 잠시 뒤 다시 시도해 주세요.") from e
    except requests.RequestException as e:
        raise ScholarError("학술 데이터베이스(OpenAlex)에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.") from e
    except ValueError as e:
        raise ScholarError("학술 데이터베이스 응답을 읽지 못했습니다. 잠시 뒤 다시 시도해 주세요.") from e
    return [_work(w) for w in payload.get("results", []) if w.get("title")]


def _work(w: dict) -> dict:
    authors = [a["author"]["display_name"] for a in (w.get("authorships") or [])[:5]
               if a.get("author") and a["author"].get("display_name")]
    location = w.get("primary_location") or {}
    source = (location.get("source") or {}).get("display_name") or ""
    doi = w.get("doi")
    url = doi or location.get("landing_page_url") or w.get("id") or ""
    return {
        "title": (w.get("title") or "").strip(),
        "authors": authors,
        "year": w.get("publication_year"),
        "venue": source,
        "citations": w.get("cited_by_count") or 0,
        "url": url,
        "abstract": _abstract(w.get("abstract_inverted_index")),
    }


def _abstract(inverted_index: dict | None, limit: int = 360) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; rebuild the running text from it."""
    if not inverted_index:
        return ""
    placed = sorted((pos, word) for word, positions in inverted_index.items() for pos in positions)
    text = " ".join(word for _, word in placed)
    return text[:limit].rstrip() + "…" if len(text) > limit else text
