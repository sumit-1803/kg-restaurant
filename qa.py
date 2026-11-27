"""Question -> SPARQL -> results -> answer, with a self-repair loop.

Pattern adapted from LangChain's GraphSparqlQAChain and the SIB `sparql-llm` project
(MIT, https://github.com/sib-swiss/sparql-llm): give the LLM the graph schema plus a few
example queries, validate and execute what it writes, and feed errors back so it can fix them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import Graph

import kg
import llm

EXAMPLES_FILE = Path(__file__).parent / "data" / "examples.json"
NOTES_FILE = Path(__file__).parent / "data" / "notes.md"
MAX_REPAIRS = 2

SPARQL_SYSTEM = """You translate questions about a restaurant knowledge graph into SPARQL 1.1 SELECT or ASK queries.
Rules:
- Use ONLY classes and properties that appear in the schema below. Never invent properties.
- Always declare the prefixes you use.
- Text values may have language tags (e.g. "vegetarian"@de). Compare text with
  FILTER(CONTAINS(LCASE(STR(?x)), "keyword")) instead of exact matches.
- Addresses and opening hours may be separate nodes; follow the links shown in the schema.
- Return human-readable values (names, cities), not only IRIs. Add LIMIT 50 unless counting.
- Answer with the query only, inside one ```sparql code block.

Prefixes available:
{prefixes}

Schema of the graph:
{schema}

Important notes about this data:
{notes}

Example questions and correct queries:
{examples}
"""

ANSWER_SYSTEM = """You answer the user's question using ONLY the SPARQL results given.
If the results are empty, say that the knowledge graph has no matching data.
Be brief. Do not invent restaurants, addresses or numbers that are not in the results."""


@dataclass
class QAResult:
    question: str
    sparql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    answer: str = ""
    attempts: list[dict] = field(default_factory=list)
    error: str | None = None


def load_examples() -> list[dict]:
    if EXAMPLES_FILE.exists():
        return json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))
    return []


def _examples_text(examples: list[dict]) -> str:
    return "\n\n".join(f"Q: {e['question']}\n```sparql\n{e['sparql']}\n```" for e in examples) or "(none)"


def extract_sparql(text: str) -> str:
    m = re.search(r"```(?:sparql)?\s*(.+?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


def generate_sparql(question: str, g: Graph, feedback: str | None = None, previous: str | None = None) -> str:
    system = SPARQL_SYSTEM.format(
        prefixes=kg.prefix_block(), schema=kg.schema_summary(g),
        notes=NOTES_FILE.read_text(encoding="utf-8") if NOTES_FILE.exists() else "(none)",
        examples=_examples_text(load_examples())
    )
    user = f"Question: {question}"
    if feedback:
        user += f"\n\nYour previous query:\n```sparql\n{previous}\n```\nIt failed or looked wrong: {feedback}\nWrite a corrected query."
    return extract_sparql(llm.chat(system, user))


def ask(question: str, g: Graph | None = None) -> QAResult:
    g = g or kg.load_graph()
    res = QAResult(question)
    feedback = previous = None
    for attempt in range(MAX_REPAIRS + 1):
        query = generate_sparql(question, g, feedback, previous)
        err = kg.validate(query)
        if err is None:
            try:
                cols, rows = kg.run_query(g, query)
            except Exception as e:  # runtime errors, e.g. bad functions
                err = f"execution error: {e}"
        res.attempts.append({"sparql": query, "error": err})
        if err is None:
            res.sparql, res.columns, res.rows = query, cols, rows
            # Empty result on the first try: give the model one chance to loosen filters.
            if not rows and attempt < MAX_REPAIRS:
                feedback, previous = "it returned no results; check property names and loosen text filters", query
                continue
            break
        feedback, previous = err, query
    else:
        res.error = res.attempts[-1]["error"]

    if not res.sparql:
        res.error = res.error or "could not produce a valid query"
        res.answer = "Sorry, I couldn't build a working query for that question."
        return res

    table = "\n".join([" | ".join(res.columns)] + [" | ".join(r) for r in res.rows[:50]])
    res.answer = llm.chat(ANSWER_SYSTEM, f"Question: {question}\n\nSPARQL results:\n{table or '(no rows)'}")
    return res


if __name__ == "__main__":
    import sys

    r = ask(" ".join(sys.argv[1:]) or "How many restaurants are in the graph?")
    print(r.sparql, "\n", r.rows[:10], "\n\n", r.answer)
