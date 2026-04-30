try:
    from .recommender import _weighted_distance
    from .embeddings import query_similar
except ImportError:
    from recommender import _weighted_distance
    from embeddings import query_similar

_DEFAULTS = {
    "favorite_genre":      "",
    "favorite_mood":       "",
    "target_energy":       0.5,
    "target_acousticness": 0.5,
    "target_valence":      0.5,
    "target_danceability": 0.5,
    "target_tempo_bpm":    110.0,
}

# Each entry: (keyword, {pref_key: value, ...})
# Genre and mood are only applied if not already set by an earlier keyword.
_KEYWORD_MAP = [
    ("upbeat",      {"target_energy": 0.80, "target_valence": 0.80}),
    ("energetic",   {"target_energy": 0.85, "favorite_mood": "energetic"}),
    ("intense",     {"target_energy": 0.90, "target_valence": 0.25, "favorite_mood": "intense"}),
    ("aggressive",  {"target_energy": 0.92, "target_valence": 0.20}),
    ("chill",       {"target_energy": 0.35, "target_valence": 0.58, "favorite_mood": "chill"}),
    ("relaxed",     {"target_energy": 0.38, "target_valence": 0.68, "favorite_mood": "relaxed"}),
    ("calm",        {"target_energy": 0.30, "target_acousticness": 0.70}),
    ("mellow",      {"target_energy": 0.35}),
    ("peaceful",    {"target_energy": 0.25, "target_valence": 0.70, "favorite_mood": "peaceful"}),
    ("focused",     {"target_energy": 0.40, "favorite_mood": "focused"}),
    ("happy",       {"target_valence": 0.85, "favorite_mood": "happy"}),
    ("sad",         {"target_valence": 0.22, "favorite_mood": "melancholic"}),
    ("melancholic", {"target_valence": 0.25, "favorite_mood": "melancholic"}),
    ("moody",       {"target_valence": 0.35, "favorite_mood": "moody"}),
    ("nostalgic",   {"target_valence": 0.65, "favorite_mood": "nostalgic"}),
    ("dark",        {"target_valence": 0.20}),
    ("positive",    {"target_valence": 0.82}),
    ("slow",        {"target_energy": 0.32, "target_tempo_bpm": 72.0}),
    ("fast",        {"target_energy": 0.85, "target_tempo_bpm": 148.0}),
    ("acoustic",    {"target_acousticness": 0.85}),
    ("unplugged",   {"target_acousticness": 0.90}),
    ("produced",    {"target_acousticness": 0.12}),
    ("synth",       {"target_acousticness": 0.10}),
    ("dance",       {"target_danceability": 0.88, "target_energy": 0.85}),
    ("danceable",   {"target_danceability": 0.88}),
    ("groove",      {"target_danceability": 0.80}),
    ("workout",     {"target_energy": 0.90, "target_tempo_bpm": 145.0, "target_danceability": 0.80}),
    ("study",       {"target_energy": 0.35, "target_acousticness": 0.75, "target_tempo_bpm": 80.0}),
    ("sleep",       {"target_energy": 0.18, "target_acousticness": 0.92, "target_tempo_bpm": 62.0}),
    ("rainy",       {"target_energy": 0.35, "target_acousticness": 0.80}),
    ("coffee",      {"target_energy": 0.40, "target_acousticness": 0.85, "favorite_mood": "relaxed"}),
    ("pop punk",    {"favorite_genre": "pop punk"}),
    ("indie pop",   {"favorite_genre": "indie pop"}),
    ("lo-fi",       {"favorite_genre": "lofi"}),
    ("lofi",        {"favorite_genre": "lofi"}),
    ("electronic",  {"favorite_genre": "electronic", "target_acousticness": 0.05}),
    ("synthwave",   {"favorite_genre": "synthwave"}),
    ("darkwave",    {"favorite_genre": "darkwave"}),
    ("classical",   {"favorite_genre": "classical"}),
    ("ambient",     {"favorite_genre": "ambient"}),
    ("country",     {"favorite_genre": "country"}),
    ("latin",       {"favorite_genre": "latin"}),
    ("blues",       {"favorite_genre": "blues"}),
    ("metal",       {"favorite_genre": "metal", "target_energy": 0.95}),
    ("jazz",        {"favorite_genre": "jazz"}),
    ("folk",        {"favorite_genre": "folk"}),
    ("rock",        {"favorite_genre": "rock"}),
    ("indie",       {"favorite_genre": "indie pop"}),
    ("punk",        {"favorite_genre": "pop punk"}),
    ("pop",         {"favorite_genre": "pop"}),
]


def extract_prefs(query: str) -> dict:
    prefs = dict(_DEFAULTS)
    lower = query.lower()
    for keyword, updates in _KEYWORD_MAP:
        if keyword in lower:
            for k, v in updates.items():
                # First genre/mood match wins; numeric values always overwrite
                if k in ("favorite_genre", "favorite_mood"):
                    if not prefs[k]:
                        prefs[k] = v
                else:
                    prefs[k] = v
    return prefs


def rag_recommend(
    query: str,
    songs_by_id: dict,
    collection,
    k: int = 10,
    semantic_weight: float = 0.7,
) -> list:
    candidates = query_similar(collection, songs_by_id, query, n_results=len(songs_by_id))
    prefs = extract_prefs(query)

    results = []
    for song, semantic_score in candidates:
        dist_score = 1.0 / (1.0 + _weighted_distance(song, prefs))
        combined = semantic_weight * semantic_score + (1.0 - semantic_weight) * dist_score

        reasons = []
        if prefs["favorite_genre"] and song["genre"] == prefs["favorite_genre"]:
            reasons.append(f"genre matches ({song['genre']})")
        if prefs["favorite_mood"] and song["mood"] == prefs["favorite_mood"]:
            reasons.append(f"mood matches ({song['mood']})")
        reasons.append(f"semantic similarity {semantic_score:.2f}")
        explanation = "Matched by: " + ", ".join(reasons)

        results.append((song, round(combined, 4), explanation))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]
