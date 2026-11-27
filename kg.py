"""Load the knowledge graph and describe its schema so an LLM can write SPARQL for it."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF
from rdflib.plugins.sparql import prepareQuery

DEFAULT_KG = Path(__file__).parent / "data" / "kg.ttl"

PREFIXES = {
    "schema": "https://schema.org/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}


@lru_cache(maxsize=2)
def load_graph(path: str | Path = DEFAULT_KG) -> Graph:
    g = Graph()
    g.parse(str(path), format="turtle")
    # The file's own prefixes win (e.g. schema: may be http:// or https://).
    for prefix, ns in g.namespaces():
        if prefix and not prefix.startswith(("brick", "csvw", "dc", "dcat", "dcmitype", "dcterms",
                                             "dcam", "doap", "foaf", "geo", "odrl", "org", "prof",
                                             "prov", "qb", "sh", "skos", "sosa", "ssn", "time",
                                             "vann", "void", "wgs", "owl")):
            PREFIXES[prefix] = str(ns)
    # Make sure the parsed file's schema: namespace is what we advertise.
    used = {str(p) for p in g.predicates()}
    if any(u.startswith("http://schema.org/") for u in used):
        PREFIXES["schema"] = "http://schema.org/"
        g.bind("schema", "http://schema.org/", replace=True)
    elif any(u.startswith("https://schema.org/") for u in used):
        PREFIXES["schema"] = "https://schema.org/"
        g.bind("schema", "https://schema.org/", replace=True)
    return g


def short(term, g: Graph) -> str:
    if isinstance(term, URIRef):
        try:
            return g.namespace_manager.normalizeUri(term)
        except Exception:
            return f"<{term}>"
    return repr(term)


@lru_cache(maxsize=4)
def schema_summary(g: Graph, examples_per_prop: int = 3, max_props: int = 80) -> str:
    """Compact text description: classes with counts, and for each class the properties
    it uses with example values. This is what the LLM sees instead of the whole graph."""
    class_counts = Counter(o for _, o in g.subject_objects(RDF.type))
    props_by_class: dict = defaultdict(Counter)
    examples: dict = defaultdict(list)
    untyped_props: Counter = Counter()

    for s, p, o in g:
        if p == RDF.type:
            continue
        types = list(g.objects(s, RDF.type)) or [None]
        for t in types:
            if t is None:
                untyped_props[p] += 1
            else:
                props_by_class[t][p] += 1
        key = (types[0], p)
        if len(examples[key]) < examples_per_prop:
            val = short(o, g) if isinstance(o, URIRef) else _lit(o)
            if val not in examples[key]:
                examples[key].append(val)

    instances = {c: set(g.subjects(RDF.type, c)) for c in class_counts}
    lines = [f"Triples: {len(g)}", "", "CLASSES (instance count) and their PROPERTIES (usage count, example values):"]
    shown = 0
    printed: list = []
    for cls, n in class_counts.most_common():
        # Many nodes carry several types (FoodEstablishment + Restaurant + WebPage).
        # Don't repeat the same property list for a subclass/co-type.
        parent = next((c for c in printed if instances[cls] <= instances[c]), None)
        if parent is not None:
            lines.append(f"\n{short(cls, g)}  ({n} instances) – a subset of {short(parent, g)}, same properties")
            continue
        printed.append(cls)
        lines.append(f"\n{short(cls, g)}  ({n} instances)")
        if not props_by_class[cls]:
            lines.append("  (no properties – only rdf:type)")
        for p, c in props_by_class[cls].most_common():
            if shown >= max_props:
                break
            ex = ", ".join(examples.get((cls, p), []))
            lines.append(f"  {short(p, g)}  ({c})  e.g. {ex}")
            shown += 1
    if untyped_props:
        lines.append("\nProperties on nodes without rdf:type (e.g. nested address/opening-hours nodes):")
        for p, c in untyped_props.most_common(30):
            ex = ", ".join(examples.get((None, p), []))
            lines.append(f"  {short(p, g)}  ({c})  e.g. {ex}")
    return "\n".join(lines)


def _lit(o) -> str:
    if isinstance(o, Literal):
        txt = str(o)
        txt = txt if len(txt) <= 40 else txt[:37] + "..."
        if o.language:
            return f'"{txt}"@{o.language}'
        if o.datatype:
            return f'"{txt}"^^{o.datatype.split("#")[-1]}'
        return f'"{txt}"'
    return "_:blank"


def prefix_block() -> str:
    return "\n".join(f"PREFIX {p}: <{ns}>" for p, ns in PREFIXES.items())


def validate(query: str) -> str | None:
    """Return None if the query parses, else the parser error (fed back to the LLM)."""
    try:
        prepareQuery(query)
        return None
    except Exception as e:  # rdflib raises several parse error types
        return str(e)


def run_query(g: Graph, query: str, limit: int = 200) -> tuple[list[str], list[list[str]]]:
    res = g.query(query)
    if res.type == "ASK":
        return ["answer"], [[str(bool(res.askAnswer))]]
    cols = [str(v) for v in res.vars]
    rows = []
    for i, row in enumerate(res):
        if i >= limit:
            break
        rows.append([("" if v is None else str(v)) for v in row])
    return cols, rows
