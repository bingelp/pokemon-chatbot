# Pokemon Chat - Local Pokemon RAG

This repo contains a local Python question-answering tool built around `pokemon.json`.

It combines:
- deterministic JSON filtering for exact queries (counts/lists/stat constraints)
- deterministic type-effectiveness logic using `pokemon_types.json` + `battle_rules.json`
- RAG retrieval fallback (Chroma + sentence-transformers) for open-ended questions

The app answers only from local project data.

## Repository Files

- `rag_pokemon.py` - main app and query logic
- `pokemon.json` - Pokemon dataset used for retrieval and structured filtering
- `pokemon_types.json` - attacking-type matchup mapping
- `battle_rules.json` - effectiveness multipliers and matchup behavior
- `requirements.txt` - Python dependencies

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python rag_pokemon.py
```

Or use the helper script (always uses `.venv/bin/python`):

```bash
./run.sh
```

If dependencies are missing, the script prints a friendly `.venv` setup message.

## Optional OpenAI Support

The script works without OpenAI. If you want LLM synthesis over retrieved context:

```bash
export OPENAI_API_KEY="your_key_here"
```

## Supported Query Types

### 1) Type Enumeration (deterministic)
- "How many fire type pokemon are there?"
- "List the fire type pokemon"

### 2) Structured Constraints (deterministic)
- "Which Pokemon are Fire type and have Speed 100?"
- "How many Fire type Pokemon have Speed 100?"

### 3) Type Matchups (deterministic)
- "Fire vs Grass/Steel"
- "Electric against Ground"

### 4) Best Attack/Defense Against Named Pokemon (deterministic)
- "Best attacking type against Charizard"
- "Best defensive type against Charizard"

### 5) Open-Ended Questions (RAG fallback)
- "Which Pokemon have high special attack in Gen 1?"

## Notes

- Chunking is record-preserving: each Pokemon entry is kept intact as one chunk.
- RAG fallback uses in-memory Chroma with `all-MiniLM-L6-v2` embeddings.
- The app returns grounded responses sourced from local files.

## Example Session

```text
$ python rag_pokemon.py
RAG system ready. Ask questions (type 'exit' to quit).

Your question> how many fire type pokemon are there?
There are 88 Fire-type Pokémon entries.

Your question> List the fire type pokemon
There are 88 Fire-type Pokémon entries. Here are the first 80: ...

Your question> Which Pokemon are Fire type and have Speed 100?
10 entries match (type=Fire, Speed=100): Charizard, Mega Charizard X, ...

Your question> Fire vs Grass/Steel
Fire vs Grass/Steel is 4x (super effective). Breakdown: Fire→Grass = 2x, Fire→Steel = 2x.

Your question> Best attacking type against Charizard
Best attacking type(s) against Charizard (Fire/Flying) are Rock at 4x (super effective).

Your question> exit
Goodbye!
```
