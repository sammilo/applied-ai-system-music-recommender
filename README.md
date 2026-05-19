# 🎵 Music Recommender Simulation Advanced AI

## Project Summary

This project builds upon the previous music recommender, which uses a simple, content-based filtering algorithm to recommend songs to users. In other words, it recommends songs that are acoustically/structurally similar to other songs the user has positively engaged with. Songs recommendations were rated based on how they aligned with user's pre-determined song preferences. 

This projects expands by allowing the user to enter natural language prompts, which are then coverted to vector that can be compared with the song data. The program prioritizes semantic simaliry over user preference more, which means that the recommended list will be based 70% on what the user requested and 30% on their personal preferences. 

--- 

## How The System Works

Each song has five continuous audio features — **energy**, **acousticness**, **valence**, **danceability**, and **tempo_bpm** — plus a **genre** and **mood** tag. The RAG recommender combines two separate signals to score every song against a user's natural-language query.

---

### Step 1 — Build the vector index (once at startup)

Each song is converted into a plain-English description by `describe_song()`:

> *"A chill lo-fi song by Artist X titled Song Y. It has low energy, highly acoustic sound, neutral emotional tone, moderately danceable, and slow tempo."*

Those descriptions are embedded with the **`all-MiniLM-L6-v2`** SentenceTransformer model and stored in a persistent **ChromaDB** vector database (`chroma_db/`). This only runs once; subsequent launches load the saved index.

---

### Step 2 — Process the user's query

When a user types a natural-language prompt (e.g., *"something chill and acoustic for studying"*), two things happen in parallel:

**2a. Semantic search** — The query is embedded with the same model and compared against every song vector using cosine similarity. This produces a **semantic score** (0–1) for every song, reflecting how well the song's overall vibe and description match the intent of the query.

**2b. Keyword extraction** — The query is scanned for known words (e.g., `chill`, `study`, `acoustic`, `jazz`) that map directly to preference values:

| Profile field | Type | What it captures |
|---|---|---|
| `favorite_genre` | string | Preferred genre label (e.g. `"jazz"`) |
| `favorite_mood` | string | Preferred mood label (e.g. `"chill"`) |
| `target_energy` | float 0–1 | How intense or calm the user wants |
| `target_acousticness` | float 0–1 | Acoustic vs. produced sound |
| `target_valence` | float 0–1 | Upbeat vs. dark/melancholic |
| `target_danceability` | float 0–1 | Rhythmic, dance-friendly feel |
| `target_tempo_bpm` | float | Preferred beats per minute |

The first genre/mood keyword match wins; numeric values always overwrite defaults.

---

### Step 3 — Score every candidate song

For each song returned by the semantic search, two scores are computed and blended:

**Distance score** — the original weighted Euclidean distance between the song's audio features and the keyword-extracted preferences, converted to a 0–1 value:

| Feature | Weight |
|---|---|
| energy | 2.0 |
| acousticness | 1.5 |
| valence | 1.5 |
| danceability | 1.0 |
| tempo (normalized ÷ 200) | 1.0 |

`dist_score = 1 / (1 + weighted_distance)`

Genre and mood matches apply multipliers to the distance before conversion: a genre match halves the distance (×0.5), a mood match multiplies it by ×0.75 — so matching songs are pushed significantly higher.

**Combined score** — semantic and distance scores are blended with a 70/30 split:

`combined = 0.7 × semantic_score + 0.3 × dist_score`

This means what the user *asked for in words* drives most of the ranking, while the audio-feature similarity provides a consistent secondary signal.

---

### Step 4 — Rank and return

Songs are sorted by combined score (highest first). The top K results are returned with an explanation listing any genre/mood matches and the raw semantic similarity score.

**Known limitations and biases**

- Keyword extraction only covers a fixed vocabulary; unusual phrasings fall back to semantic similarity alone.
- The feature weights and the 70/30 blend ratio are designer choices, not values learned from listening behavior.
- The catalog is small; genres and moods not represented in `data/songs.csv` cannot be recommended.
- The system always returns the closest matches and never introduces deliberate variety, which can create a filter bubble.

## Data Flow

```
flowchart TD
    A[(data/songs.csv\nid · title · artist · genre · mood\nenergy · tempo_bpm · valence\ndanceability · acousticness)]

    A --> B[Load all songs into memory]
    B --> C["describe_song()\nConvert each song to plain-English description\n'A chill lo-fi song with low energy...'"]
    C --> D[(ChromaDB Vector Index\nall-MiniLM-L6-v2 embeddings\npersisted to chroma_db/\nbuilt once — loaded on reuse)]

    E([User natural language query\ne.g. 'something chill and acoustic for studying'])

    E --> F[Embed query with\nall-MiniLM-L6-v2]
    E --> G[Scan for keywords\nupbeat · chill · acoustic · jazz · study ...]

    F --> H[Cosine similarity search\nagainst ChromaDB]
    D --> H
    H --> I[All songs ranked by\nsemantic score 0.0–1.0]

    G --> J[Map keywords → preference values\ntarget_energy · target_valence · ...\nfavorite_genre · favorite_mood]

    subgraph SCORE ["Score each candidate"]
        I --> K[semantic_score\nfrom cosine distance]
        J --> L[Weighted Euclidean distance\nenergy×2.0 · acousticness×1.5 · valence×1.5\ndanceability×1.0 · tempo_norm×1.0\ngenre match → distance×0.5\nmood match → distance×0.75\ndist_score = 1 ÷ (1 + distance)]
        K --> M["combined = 0.7 × semantic_score\n+ 0.3 × dist_score"]
        L --> M
    end

    M --> N[Sort by combined score descending]
    N --> O[Slice top K songs]
    O --> P([Output: Ranked Recommendations\ntitle · combined score · explanation])
```

## Getting Started

### Setup

1. Create a virtual environment (optional but recommended):

   ```bash
      python -m venv .venv
      source .venv/bin/activate      # Mac or Linux
      .venv\Scripts\activate         # Windows

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python -m src.main
```

### Running Tests

Run the starter tests with:

```bash
pytest
```

You can add more tests in `tests/test_recommender.py`.

---

## Experiments You Tried

1. Requested "fast and upbeat music":
   The algorithm returned a list of songs with high tempo and danceability.

2. Requested "sad music for a rainy day":
   The algorithm returned songs higher on the acoustic level and songs tagged with "negative" keywords. 
---

## Limitations and Risks

The algorithm has a harder time accurately accounting for mixed/nuanced prompts, such as "I want happy music that's a little bit sad."
It also has a very small catalog to pull songs from, so the recommendations offered are limited in terms of genre, artists, etc. 

---

## Reflection

[**Model Card**](model_card.md)

Ulitimately, the AI recommender is only as good as its data and testing. 
This algorithm would be much more robust and efficient if it had way more songs to pull from. 
It would also benefit from many more test cases to ensure it always recommends music that aligns with the prompt.

---
