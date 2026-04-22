"""
Research agent tools — Wikipedia-backed lookup + a scratch-note buffer.

The agent uses search → sections/summary → targeted read → take_note, then
synthesizes a final answer referencing its notes.

Dependency: pip install wikipedia-api requests
"""
import json
from typing import List

import requests
import wikipediaapi

_WIKI = wikipediaapi.Wikipedia(
    user_agent="HW3-ResearchAgent/1.0 (academic use)",
    language="en",
)

NOTES: List[str] = []


def reset_notes() -> None:
    NOTES.clear()


def search_wikipedia(query: str) -> str:
    """Search Wikipedia for the given query. Returns up to 5 matching article
    titles with snippets. Use this first to locate relevant pages."""
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        headers={"User-Agent": "HW3-ResearchAgent/1.0 (academic use)"},
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 5,
        },
        timeout=10,
    )

    r.raise_for_status()
    hits = r.json().get("query", {}).get("search", [])
    if not hits:
        return "No results."
    return json.dumps([
        {"title": h["title"], "snippet": h["snippet"]}
        for h in hits
    ])



def get_wikipedia_summary(title: str) -> str:
    """Return the short intro summary (~2 paragraphs) of a Wikipedia article.
    Use this to decide whether the page is worth reading in full."""
    page = _WIKI.page(title)
    if not page.exists():
        return f"Error: page '{title}' not found"
    return json.dumps({
        "title": page.title,
        "summary": page.summary[:2000],
        "url": page.fullurl,
    })


def get_page_sections(title: str) -> str:
    """List the top-level section headings of an article. Use this before
    reading the full page to target a specific section."""
    page = _WIKI.page(title)
    if not page.exists():
        return f"Error: page '{title}' not found"
    return json.dumps({
        "title": page.title,
        "sections": [s.title for s in page.sections],
    })


def read_wikipedia_section(title: str, section: str) -> str:
    """Read one named section of a Wikipedia article (truncated to 4000 chars).
    Case-insensitive match on the section heading."""
    page = _WIKI.page(title)
    if not page.exists():
        return f"Error: page '{title}' not found"
    for sec in page.sections:
        if sec.title.lower() == section.lower():
            text = sec.text or "(section is empty)"
            return json.dumps({
                "title": page.title,
                "section": sec.title,
                "text": text[:4000],
            })
    return f"Error: section '{section}' not found on '{title}'"


def read_wikipedia_page(title: str) -> str:
    """Fetch the full article text (truncated to 6000 chars). Prefer
    get_page_sections + read_wikipedia_section for long articles."""
    page = _WIKI.page(title)
    if not page.exists():
        return f"Error: page '{title}' not found"
    return json.dumps({
        "title": page.title,
        "text": page.text[:6000],
        "url": page.fullurl,
    })


def take_note(content: str) -> str:
    """Record a finding (fact, quote, figure) during research. Always cite the
    source article title in the note text. Reference these notes when writing
    the final answer."""
    NOTES.append(content)
    return json.dumps({"note_index": len(NOTES) - 1, "total_notes": len(NOTES)})


def view_notes() -> str:
    """Return all notes taken so far, in order."""
    return json.dumps({"notes": NOTES})
