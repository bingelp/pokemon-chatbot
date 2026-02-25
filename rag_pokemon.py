#!/usr/bin/env python3
"""
Simple local RAG over pokemon.json

Install:
  pip install -U langchain langchain-community langchain-text-splitters chromadb sentence-transformers

Optional (for generative answer synthesis):
  pip install -U langchain-openai
  export OPENAI_API_KEY="your_key_here"

Run:
  python rag_pokemon.py

Notes:
- Uses only local files: pokemon.json, pokemon_types.json, and battle_rules.json.
- Supports direct type-effectiveness answers (e.g., Fire vs Grass/Steel).
- Supports best attacking/defensive type queries against a named Pokémon.
- For non-matchup questions, it runs RAG retrieval over pokemon.json only.
- If OPENAI_API_KEY is not set, it uses a deterministic grounded fallback answer.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Iterable, List, Optional

_IMPORT_ERROR: Optional[Exception] = None
try:
    from langchain_core.documents import Document

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    from langchain_community.vectorstores import Chroma
except ModuleNotFoundError as exc:
    _IMPORT_ERROR = exc
    Document = object  # type: ignore[assignment]
    HuggingFaceEmbeddings = None  # type: ignore[assignment]
    Chroma = object  # type: ignore[assignment]


def _print_dependency_help_and_exit() -> None:
    """Print a friendly env setup message and exit when required libs are missing."""
    print("Missing Python dependencies for rag_pokemon.py.")
    if _IMPORT_ERROR:
        print(f"Details: {_IMPORT_ERROR}")
    print("Use the project virtual environment:")
    print("  source .venv/bin/activate")
    print("  pip install -r requirements.txt")
    print("  python rag_pokemon.py")
    sys.exit(1)


def load_pokemon_records(json_path: str | Path) -> List[dict]:
    """Load pokemon.json as raw records."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Expected top-level JSON array in pokemon.json")

    return [row for row in data if isinstance(row, dict)]


def load_pokemon_index(json_path: str | Path) -> dict[str, dict]:
    """Load pokemon.json and index records by lowercase name."""
    data = load_pokemon_records(json_path)

    index: dict[str, dict] = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        name = _normalize_value(row.get("name")).lower()
        if not name or name == "n/a":
            continue
        index[name] = row

    return index


def load_type_chart(types_json_path: str | Path) -> dict[str, dict[str, set[str]]]:
    """Load pokemon_types.json into a normalized lookup table."""
    path = Path(types_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Type chart file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    chart: dict[str, dict[str, set[str]]] = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        type_name = _normalize_value(row.get("name")).lower()
        chart[type_name] = {
            "strengths": {str(x).strip().lower() for x in row.get("strengths", []) if str(x).strip()},
            "weaknesses": {str(x).strip().lower() for x in row.get("weaknesses", []) if str(x).strip()},
            "immunes": {str(x).strip().lower() for x in row.get("immunes", []) if str(x).strip()},
        }

    return chart


def load_battle_rules(rules_json_path: str | Path) -> dict:
    """Load effectiveness multipliers and behavior from battle_rules.json."""
    path = Path(rules_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Battle rules file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        rules = json.load(file)

    defaults = {
        "super_effective_multiplier": 2.0,
        "not_very_effective_multiplier": 0.5,
        "immune_multiplier": 0.0,
        "neutral_multiplier": 1.0,
        "dual_type_mode": "multiply",
    }

    defaults.update(rules if isinstance(rules, dict) else {})
    return defaults


def _normalize_value(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, str):
        return value.strip() or "N/A"
    return str(value)


def record_to_structured_text(record: dict) -> str:
    """Convert one JSON object to a compact key:value block for embedding."""
    lines = [f"{key}: {_normalize_value(value)}" for key, value in record.items()]
    return "\n".join(lines)


def load_and_preprocess_data(json_path: str | Path) -> List[Document]:
    """Load pokemon.json and convert each row into a LangChain Document."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Expected top-level JSON array in pokemon.json")

    docs: List[Document] = []
    for index, record in enumerate(data):
        if not isinstance(record, dict):
            continue

        doc_text = record_to_structured_text(record)
        docs.append(
            Document(
                page_content=doc_text,
                metadata={
                    "row_index": index,
                    "name": _normalize_value(record.get("name")),
                    "pokedex_number": _normalize_value(record.get("id")),
                },
            )
        )

    return docs


def chunk_documents(documents: Iterable[Document], chunk_size: int = 300, chunk_overlap: int = 50) -> List[Document]:
    """Create record-preserving chunks so each Pokemon entry stays fully intact."""
    chunked_docs: List[Document] = []
    for doc in documents:
        text = doc.page_content.strip()
        if not text:
            continue

        metadata = dict(doc.metadata)
        metadata.update(
            {
                "chunk_strategy": "record_preserving",
                "chunk_index": 0,
                "chunk_total": 1,
                "requested_chunk_size": chunk_size,
                "requested_chunk_overlap": chunk_overlap,
            }
        )
        chunked_docs.append(Document(page_content=text, metadata=metadata))

    return chunked_docs


def build_vector_store(documents: List[Document]) -> Chroma:
    """Create an in-memory Chroma vector store from chunked documents."""
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_name="pokemon_rag",
    )


def retrieve_context(vector_store: Chroma, query: str, k: int = 5) -> List[Document]:
    """Retrieve top-k similar chunks for a user question."""
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    if hasattr(retriever, "invoke"):
        return retriever.invoke(query)
    return retriever.get_relevant_documents(query)


def _extract_matchup_from_query(query: str, available_types: set[str]) -> Optional[tuple[str, List[str]]]:
    """Parse queries like 'Fire vs Grass/Steel' into attacker + target types."""
    normalized = re.sub(r"\s+", " ", query.strip())
    match = re.search(r"([A-Za-z]+)\s*(?:vs|versus|against)\s*([A-Za-z/,&\s]+)", normalized, flags=re.IGNORECASE)
    if not match:
        return None

    attacker = match.group(1).strip().lower()
    right_side = match.group(2)
    target_candidates = [p.strip().lower() for p in re.split(r"[/,&\s]+", right_side) if p.strip()]

    if attacker not in available_types:
        return None

    target_types = [t for t in target_candidates if t in available_types]
    if not target_types:
        return None

    return attacker, target_types[:2]


def _single_type_multiplier(attacker: str, defender: str, type_chart: dict[str, dict[str, set[str]]], rules: dict) -> float:
    attacker_info = type_chart.get(attacker, {})
    if defender in attacker_info.get("immunes", set()):
        return float(rules["immune_multiplier"])
    if defender in attacker_info.get("strengths", set()):
        return float(rules["super_effective_multiplier"])
    if defender in attacker_info.get("weaknesses", set()):
        return float(rules["not_very_effective_multiplier"])
    return float(rules["neutral_multiplier"])


def _effectiveness_label(multiplier: float) -> str:
    if multiplier == 0:
        return "no effect"
    if multiplier > 1:
        return "super effective"
    if 0 < multiplier < 1:
        return "not very effective"
    return "neutral"


def _try_type_matchup_answer(query: str, type_chart: dict[str, dict[str, set[str]]], rules: dict) -> Optional[str]:
    """Return a direct computed answer for type matchup questions, else None."""
    parsed = _extract_matchup_from_query(query, set(type_chart.keys()))
    if not parsed:
        return None

    attacker, defender_types = parsed

    multiplier = 1.0
    component_parts = []
    for defender in defender_types:
        part = _single_type_multiplier(attacker, defender, type_chart, rules)
        component_parts.append(f"{attacker.title()}→{defender.title()} = {part:g}x")
        multiplier *= part

    label = _effectiveness_label(multiplier)
    target_text = "/".join(t.title() for t in defender_types)
    detail_text = ", ".join(component_parts)
    return f"{attacker.title()} vs {target_text} is {multiplier:g}x ({label}). Breakdown: {detail_text}."


def _extract_pokemon_name_from_query(query: str, known_names: Iterable[str]) -> Optional[str]:
    lowered = query.lower()
    sorted_names = sorted(known_names, key=len, reverse=True)
    for name in sorted_names:
        if name in lowered:
            return name
    return None


def _get_defender_types(record: dict, available_types: set[str]) -> List[str]:
    type_1 = _normalize_value(record.get("type_1")).lower()
    type_2 = _normalize_value(record.get("type_2")).lower()

    types = []
    if type_1 in available_types:
        types.append(type_1)
    if type_2 in available_types and type_2 not in types:
        types.append(type_2)
    return types


def _try_best_attacking_type_answer(
    query: str,
    pokemon_index: dict[str, dict],
    type_chart: dict[str, dict[str, set[str]]],
    rules: dict,
) -> Optional[str]:
    """Answer queries like 'best attacking type against Charizard'."""
    query_lower = query.lower()
    intent = re.search(r"\b(best|strongest|most effective|weak to|weakness|counter)\b", query_lower)
    target_marker = re.search(r"\b(against|vs|versus)\b", query_lower)
    if not intent or not target_marker:
        return None

    matched_name = _extract_pokemon_name_from_query(query, pokemon_index.keys())
    if not matched_name:
        return None

    record = pokemon_index[matched_name]
    defender_types = _get_defender_types(record, set(type_chart.keys()))
    if not defender_types:
        return None

    scored_attackers: List[tuple[str, float]] = []
    for attacker in sorted(type_chart.keys()):
        multiplier = 1.0
        for defender in defender_types:
            multiplier *= _single_type_multiplier(attacker, defender, type_chart, rules)
        scored_attackers.append((attacker, multiplier))

    max_multiplier = max(mult for _, mult in scored_attackers)
    best_attackers = [attacker.title() for attacker, mult in scored_attackers if mult == max_multiplier]

    display_name = _normalize_value(record.get("name"))
    defender_text = "/".join(defender.title() for defender in defender_types)
    best_text = ", ".join(best_attackers)
    label = _effectiveness_label(max_multiplier)

    return (
        f"Best attacking type(s) against {display_name} ({defender_text}) are {best_text} "
        f"at {max_multiplier:g}x ({label})."
    )


def _try_best_defensive_type_answer(
    query: str,
    pokemon_index: dict[str, dict],
    type_chart: dict[str, dict[str, set[str]]],
    rules: dict,
) -> Optional[str]:
    """Answer queries like 'best defensive type against Charizard'."""
    query_lower = query.lower()
    intent = re.search(r"\b(defensive|defense|resist|resists|resistant|tank|least damage|best type to defend)\b", query_lower)
    if not intent:
        return None

    matched_name = _extract_pokemon_name_from_query(query, pokemon_index.keys())
    if not matched_name:
        return None

    attacker_record = pokemon_index[matched_name]
    attacker_types = _get_defender_types(attacker_record, set(type_chart.keys()))
    if not attacker_types:
        return None

    candidates: List[tuple[str, float, float]] = []
    for defender_type in sorted(type_chart.keys()):
        incoming = [_single_type_multiplier(attacker_type, defender_type, type_chart, rules) for attacker_type in attacker_types]
        worst_case = max(incoming)
        average = sum(incoming) / len(incoming)
        candidates.append((defender_type, worst_case, average))

    best_worst = min(worst for _, worst, _ in candidates)
    best_average = min(avg for _, worst, avg in candidates if worst == best_worst)
    best_defenders = [
        defender.title()
        for defender, worst, avg in candidates
        if worst == best_worst and avg == best_average
    ]

    display_name = _normalize_value(attacker_record.get("name"))
    attacker_text = "/".join(t.title() for t in attacker_types)
    defenders_text = ", ".join(best_defenders)

    return (
        f"Best defensive single type(s) against {display_name} ({attacker_text}) are {defenders_text}. "
        f"Worst-case incoming multiplier is {best_worst:g}x (tie-breaker avg {best_average:g}x)."
    )


def _extract_single_type_from_query(query: str, available_types: set[str]) -> Optional[str]:
    query_lower = query.lower()
    found_types = [t for t in sorted(available_types) if re.search(rf"\b{re.escape(t)}\b", query_lower)]
    if len(found_types) == 1:
        return found_types[0]
    return None


def _try_type_enumeration_answer(
    query: str,
    pokemon_records: List[dict],
    available_types: set[str],
) -> Optional[str]:
    """Handle count/list questions like 'how many fire type pokemon' and 'list fire type pokemon'."""
    query_lower = query.lower()
    type_name = _extract_single_type_from_query(query, available_types)
    if not type_name:
        return None

    asks_about_type = bool(re.search(r"\btype\b", query_lower) or re.search(r"\bpokemon\b", query_lower))
    asks_count = bool(re.search(r"\b(how many|count|number of|total)\b", query_lower))
    asks_list = bool(re.search(r"\b(list|show|which|what are|give me|name)\b", query_lower))
    if not asks_about_type or (not asks_count and not asks_list):
        return None

    has_extra_filters = bool(
        re.search(
            r"\b(with|where|having|speed|hp|attack|defense|sp\.?\s*atk|sp\.?\s*def|generation|base stat total|"
            r"legendary|mythical|mega|pokedex)\b",
            query_lower,
        )
        or re.search(r"\d+", query_lower)
    )
    if has_extra_filters:
        return None

    matching_records = []
    for row in pokemon_records:
        type_1 = _normalize_value(row.get("type_1")).lower()
        type_2 = _normalize_value(row.get("type_2")).lower()
        if type_name == type_1 or type_name == type_2:
            matching_records.append(row)

    names = [_normalize_value(row.get("name")) for row in matching_records]
    count = len(names)

    if asks_count and not asks_list:
        return f"There are {count} {type_name.title()}-type Pokémon entries."

    if count == 0:
        return f"There are no {type_name.title()}-type Pokémon entries."

    max_names = 80
    shown = names[:max_names]
    remaining = count - len(shown)
    names_text = ", ".join(shown)
    if remaining > 0:
        return (
            f"There are {count} {type_name.title()}-type Pokémon entries. "
            f"Here are the first {len(shown)}: {names_text}. (+{remaining} more)"
        )

    return f"There are {count} {type_name.title()}-type Pokémon entries: {names_text}."


def _extract_numeric_stat_constraints(query: str) -> dict[str, int]:
    query_lower = query.lower()
    patterns = {
        "hp": ["hp"],
        "atk": ["attack", "atk"],
        "def": ["defense", "def"],
        "s_atk": ["sp atk", "sp. atk", "special attack", "s atk", "s_atk"],
        "s_def": ["sp def", "sp. def", "special defense", "s def", "s_def"],
        "speed": ["speed"],
        "base_stat_total": ["base stat total", "bst", "base_stat_total"],
        "generation": ["generation", "gen"],
        "id": ["pokedex number", "dex number", "id"],
    }

    constraints: dict[str, int] = {}
    for stat_key, aliases in patterns.items():
        for alias in aliases:
            match = re.search(rf"\b{re.escape(alias)}\b\s*(?:=|is|of|:)?\s*(\d+)", query_lower)
            if match:
                constraints[stat_key] = int(match.group(1))
                break

    return constraints


def _try_structured_filter_answer(
    query: str,
    pokemon_records: List[dict],
    available_types: set[str],
) -> Optional[str]:
    """Handle constrained filters like 'Fire type with Speed 100'."""
    query_lower = query.lower()
    asks_for_pokemon = bool(re.search(r"\b(pokemon|pokémon|which|list|show|give me|find|have)\b", query_lower))
    if not asks_for_pokemon:
        return None

    type_name = _extract_single_type_from_query(query, available_types)
    stat_constraints = _extract_numeric_stat_constraints(query)
    if not stat_constraints:
        return None

    matches = []
    for row in pokemon_records:
        if type_name:
            type_1 = _normalize_value(row.get("type_1")).lower()
            type_2 = _normalize_value(row.get("type_2")).lower()
            if type_name not in {type_1, type_2}:
                continue

        passed = True
        for stat_key, expected in stat_constraints.items():
            value = row.get(stat_key)
            try:
                if int(value) != expected:
                    passed = False
                    break
            except (TypeError, ValueError):
                passed = False
                break

        if passed:
            matches.append(row)

    count = len(matches)
    count_intent = bool(re.search(r"\b(how many|count|number of|total)\b", query_lower))
    if count_intent:
        return f"There are {count} matching Pokémon entries."

    if count == 0:
        return "There are no Pokémon entries matching those constraints."

    names = [_normalize_value(row.get("name")) for row in matches]
    max_names = 40
    shown = names[:max_names]
    remaining = count - len(shown)

    details = []
    if type_name:
        details.append(f"type={type_name.title()}")
    for stat_key, expected in stat_constraints.items():
        details.append(f"{stat_key}={expected}")
    constraint_text = ", ".join(details) if details else "provided constraints"

    names_text = ", ".join(shown)
    if remaining > 0:
        return (
            f"{count} entries match ({constraint_text}). "
            f"First {len(shown)}: {names_text}. (+{remaining} more)"
        )

    return f"{count} entries match ({constraint_text}): {names_text}."


def _format_context_docs(documents: List[Document]) -> str:
    blocks = []
    for idx, doc in enumerate(documents, start=1):
        name = doc.metadata.get("name", "Unknown")
        row_idx = doc.metadata.get("row_index", "?")
        blocks.append(f"[Source {idx} | row_index={row_idx} | name={name}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def _try_llm_grounded_answer(query: str, context_docs: List[Document]) -> Optional[str]:
    """Use OpenAI only when API key + package are available; otherwise return None."""
    if not os.getenv("OPENAI_API_KEY"):
        return None

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.prompts import ChatPromptTemplate
    except Exception:
        return None

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        """
You are a factual assistant. Answer ONLY from the provided context.
If the answer is not in the context, say: "I don't know based on pokemon.json."

Question:
{question}

Context:
{context}

Requirements:
- Keep the answer concise.
- Mention relevant Pokemon names when possible.
- Do not use outside knowledge.
""".strip()
    )

    chain = prompt | llm
    context = _format_context_docs(context_docs)
    response = chain.invoke({"question": query, "context": context})
    return getattr(response, "content", str(response)).strip()


def _extractive_grounded_answer(query: str, context_docs: List[Document]) -> str:
    """Deterministic fallback answer based only on retrieved context snippets."""
    if not context_docs:
        return "I don't know based on pokemon.json."

    query_lower = query.lower()
    query_terms = [t for t in re.findall(r"[A-Za-z0-9]+", query_lower) if len(t) > 2]
    exact_stat_constraints: List[str] = []
    stat_aliases = {
        "hp": ["hp"],
        "atk": ["attack", "atk"],
        "def": ["defense", "def"],
        "s_atk": ["sp atk", "sp. atk", "special attack", "s atk", "s_atk"],
        "s_def": ["sp def", "sp. def", "special defense", "s def", "s_def"],
        "speed": ["speed"],
        "base_stat_total": ["base stat total", "bst", "base_stat_total"],
        "generation": ["generation", "gen"],
        "id": ["pokedex number", "dex number", "id"],
    }
    for canonical_key, aliases in stat_aliases.items():
        for alias in aliases:
            pattern = rf"\b{re.escape(alias)}\b\s*(?:=|is|of|:)?\s*(\d+)"
            match = re.search(pattern, query_lower)
            if match:
                exact_stat_constraints.append(f"{canonical_key}: {match.group(1)}")
                break

    scored: List[tuple[int, Document]] = []
    for doc in context_docs:
        text_lower = doc.page_content.lower()
        score = sum(1 for term in query_terms if term in text_lower)
        score += sum(8 for constraint in exact_stat_constraints if constraint in text_lower)

        if "type" in query_lower:
            for poke_type in [
                "normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison", "ground",
                "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy",
            ]:
                if re.search(rf"\b{poke_type}\b", query_lower):
                    if f"type_1: {poke_type}" in text_lower or f"type_2: {poke_type}" in text_lower:
                        score += 6
        scored.append((score, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_docs = [doc for _, doc in scored[:3]]

    lines = []
    for doc in top_docs:
        name = doc.metadata.get("name", "Unknown")
        row_index = doc.metadata.get("row_index", "?")

        key_lines = []
        for line in doc.page_content.splitlines():
            line_lower = line.lower()
            if any(term in line_lower for term in query_terms):
                key_lines.append(line)

        if not key_lines:
            key_lines = doc.page_content.splitlines()[:4]

        lines.append(f"- {name} (row {row_index}): " + "; ".join(key_lines[:5]))

    return "I found:\n" + "\n".join(lines)


def ask_pokemon_question(
    query: str,
    vector_store: Chroma,
    type_chart: Optional[dict[str, dict[str, set[str]]]] = None,
    rules: Optional[dict] = None,
    pokemon_index: Optional[dict[str, dict]] = None,
    pokemon_records: Optional[List[dict]] = None,
    k: int = 5,
) -> str:
    """
    Main RAG function: retrieves relevant chunks and returns a grounded answer.
    """
    if type_chart and rules:
        if pokemon_records:
            filtered_answer = _try_structured_filter_answer(query, pokemon_records, set(type_chart.keys()))
            if filtered_answer:
                return filtered_answer

            enumeration_answer = _try_type_enumeration_answer(query, pokemon_records, set(type_chart.keys()))
            if enumeration_answer:
                return enumeration_answer

        if pokemon_index:
            best_defensive_answer = _try_best_defensive_type_answer(query, pokemon_index, type_chart, rules)
            if best_defensive_answer:
                return best_defensive_answer

            best_type_answer = _try_best_attacking_type_answer(query, pokemon_index, type_chart, rules)
            if best_type_answer:
                return best_type_answer

        type_answer = _try_type_matchup_answer(query, type_chart, rules)
        if type_answer:
            return type_answer

    context_docs = retrieve_context(vector_store, query, k=k)

    llm_answer = _try_llm_grounded_answer(query, context_docs)
    if llm_answer:
        return llm_answer

    return _extractive_grounded_answer(query, context_docs)


def main() -> None:
    if _IMPORT_ERROR is not None:
        _print_dependency_help_and_exit()

    base_dir = Path(__file__).resolve().parent
    json_path = base_dir / "pokemon.json"
    type_chart_path = base_dir / "pokemon_types.json"
    battle_rules_path = base_dir / "battle_rules.json"

    print("Loading and preprocessing pokemon.json...")
    pokemon_records = load_pokemon_records(json_path)
    pokemon_index = load_pokemon_index(json_path)
    raw_docs = load_and_preprocess_data(json_path)
    chunked_docs = chunk_documents(raw_docs)
    type_chart = load_type_chart(type_chart_path)
    rules = load_battle_rules(battle_rules_path)

    print(f"Loaded {len(raw_docs)} records and created {len(chunked_docs)} chunks.")
    print("Building in-memory vector store...")
    vector_store = build_vector_store(chunked_docs)
    print("RAG system ready. Ask questions (type 'exit' to quit).")

    sample_question = "Which Pokemon are Fire type and have Speed 100?"
    sample_answer = ask_pokemon_question(
        sample_question,
        vector_store,
        type_chart=type_chart,
        rules=rules,
        pokemon_index=pokemon_index,
        pokemon_records=pokemon_records,
    )
    print("\nSample question:", sample_question)
    print("Sample answer:", sample_answer)

    matchup_question = "Fire vs Grass/Steel"
    matchup_answer = ask_pokemon_question(
        matchup_question,
        vector_store,
        type_chart=type_chart,
        rules=rules,
        pokemon_index=pokemon_index,
        pokemon_records=pokemon_records,
    )
    print("\nType matchup question:", matchup_question)
    print("Type matchup answer:", matchup_answer)

    best_type_question = "Best attacking type against Charizard"
    best_type_answer = ask_pokemon_question(
        best_type_question,
        vector_store,
        type_chart=type_chart,
        rules=rules,
        pokemon_index=pokemon_index,
        pokemon_records=pokemon_records,
    )
    print("\nBest type question:", best_type_question)
    print("Best type answer:", best_type_answer)

    best_defense_question = "Best defensive type against Charizard"
    best_defense_answer = ask_pokemon_question(
        best_defense_question,
        vector_store,
        type_chart=type_chart,
        rules=rules,
        pokemon_index=pokemon_index,
        pokemon_records=pokemon_records,
    )
    print("\nBest defense question:", best_defense_question)
    print("Best defense answer:", best_defense_answer)

    while True:
        user_query = input("\nYour question> ").strip()
        if user_query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not user_query:
            continue

        answer = ask_pokemon_question(
            user_query,
            vector_store,
            type_chart=type_chart,
            rules=rules,
            pokemon_index=pokemon_index,
            pokemon_records=pokemon_records,
        )
        print(answer)


if __name__ == "__main__":
    main()
