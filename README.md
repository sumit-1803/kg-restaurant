# Niedersachsen Restaurant KG – Natural-Language Q&A

Bonus project for *Creation and Application of Knowledge Graphs* (LUH, WiSe 2026/27).

Ask questions in plain English (or German) about restaurants in Lower Saxony. An LLM turns
the question into SPARQL, the query runs on the knowledge graph, and the answer is written
**only from the query results**, with the SPARQL shown for transparency.

## How it works

```
question ──► LLM (schema + example queries) ──► SPARQL ──► validate & run on KG (rdflib)
                    ▲                                              │
                    └──────── error / empty result fed back ◄──────┘   (up to 2 repairs)
                                                                   │
                                     results ──► LLM writes the answer from results only
```

| File | What it does |
|---|---|
| `kg.py` | Loads the Turtle file, builds a compact schema summary for the LLM, validates and runs SPARQL |
| `llm.py` | One function to call any OpenAI-compatible LLM (Groq, Ollama, Gemini, OpenAI) |
| `qa.py` | The pipeline: generate SPARQL → validate → execute → self-repair → answer |
| `app.py` | Streamlit chat UI |
| `evaluate.py` | Runs `data/test_questions.json`, compares with gold queries, reports accuracy and F1 |
| `data/kg.ttl` | The knowledge graph (`motores_niedersachsen_gastro.ttl`) |
| `data/examples.json` | Few-shot question → SPARQL examples shown to the LLM |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # add a free Groq key, or point it to local Ollama
streamlit run app.py          # chat UI on http://localhost:8501
python evaluate.py            # evaluation numbers for the report
```

## Credits

- Data: *motores_niedersachsen_gastro.ttl*, provided by the course (L3S / TIB, motores.ai).
- The generate → validate → repair pattern follows LangChain's `GraphSparqlQAChain` and the
  SIB [`sparql-llm`](https://github.com/sib-swiss/sparql-llm) project (MIT licence).
- Built with [rdflib](https://github.com/RDFLib/rdflib) and [Streamlit](https://streamlit.io).
