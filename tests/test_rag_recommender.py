import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from embeddings import describe_song, query_similar
from rag_recommender import extract_prefs, rag_recommend
from recommender import load_songs


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def songs():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")
    return load_songs(csv_path)


@pytest.fixture(scope="session")
def songs_by_id(songs):
    return {s["id"]: s for s in songs}


@pytest.fixture(scope="session")
def collection(songs):
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    client = chromadb.EphemeralClient()
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    col = client.create_collection(
        name="test_songs",
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    col.add(
        ids=[str(s["id"]) for s in songs],
        documents=[describe_song(s) for s in songs],
        metadatas=[{"song_id": s["id"]} for s in songs],
    )
    return col


# ---------------------------------------------------------------------------
# describe_song
# ---------------------------------------------------------------------------

def test_describe_song_contains_title_and_artist():
    song = {"id": 1, "title": "Test Song", "artist": "Test Artist", "genre": "pop",
            "mood": "happy", "energy": 0.8, "tempo_bpm": 120.0,
            "valence": 0.8, "danceability": 0.75, "acousticness": 0.2}
    desc = describe_song(song)
    assert "Test Song" in desc
    assert "Test Artist" in desc


def test_describe_song_contains_genre_and_mood():
    song = {"id": 1, "title": "X", "artist": "Y", "genre": "jazz",
            "mood": "relaxed", "energy": 0.4, "tempo_bpm": 90.0,
            "valence": 0.6, "danceability": 0.5, "acousticness": 0.85}
    desc = describe_song(song)
    assert "jazz" in desc
    assert "relaxed" in desc


def test_describe_song_includes_energy_label():
    song = {"id": 1, "title": "X", "artist": "Y", "genre": "metal",
            "mood": "intense", "energy": 0.97, "tempo_bpm": 176.0,
            "valence": 0.2, "danceability": 0.6, "acousticness": 0.06}
    desc = describe_song(song)
    assert "very high energy" in desc


def test_describe_song_is_nonempty_string():
    song = {"id": 2, "title": "Midnight Coding", "artist": "LoRoom", "genre": "lofi",
            "mood": "chill", "energy": 0.42, "tempo_bpm": 78.0,
            "valence": 0.56, "danceability": 0.62, "acousticness": 0.71}
    desc = describe_song(song)
    assert isinstance(desc, str)
    assert len(desc) > 20


# ---------------------------------------------------------------------------
# extract_prefs
# ---------------------------------------------------------------------------

def test_extract_prefs_returns_all_required_keys():
    prefs = extract_prefs("I want some music")
    required = {
        "favorite_genre", "favorite_mood",
        "target_energy", "target_acousticness", "target_valence",
        "target_danceability", "target_tempo_bpm",
    }
    assert required.issubset(prefs.keys())


def test_extract_prefs_defaults_for_unknown_query():
    prefs = extract_prefs("xyzzy gibberish")
    assert prefs["favorite_genre"] == ""
    assert prefs["favorite_mood"] == ""
    assert prefs["target_energy"] == 0.5


def test_extract_prefs_maps_jazz_keyword():
    prefs = extract_prefs("something jazzy and slow")
    assert prefs["favorite_genre"] == "jazz"


def test_extract_prefs_maps_chill_keyword():
    prefs = extract_prefs("chill background music")
    assert prefs["target_energy"] < 0.5
    assert prefs["favorite_mood"] == "chill"


def test_extract_prefs_maps_workout_keyword():
    prefs = extract_prefs("workout pump-up music")
    assert prefs["target_energy"] > 0.8
    assert prefs["target_tempo_bpm"] > 130


def test_extract_prefs_first_genre_wins():
    # "jazz" appears before "pop" in the query; the first matched genre should win
    prefs = extract_prefs("jazz and pop vibes")
    assert prefs["favorite_genre"] == "jazz"


def test_extract_prefs_multi_genre_phrase_takes_priority():
    # "pop punk" is a longer phrase and appears first in _KEYWORD_MAP
    prefs = extract_prefs("I love pop punk energy")
    assert prefs["favorite_genre"] == "pop punk"


# ---------------------------------------------------------------------------
# query_similar (integration — requires sentence-transformers model)
# ---------------------------------------------------------------------------

def test_query_similar_returns_list(collection, songs_by_id):
    results = query_similar(collection, songs_by_id, "relaxing acoustic music", n_results=5)
    assert isinstance(results, list)
    assert len(results) == 5


def test_query_similar_scores_in_range(collection, songs_by_id):
    results = query_similar(collection, songs_by_id, "dark heavy metal", n_results=5)
    for _, score in results:
        assert 0.0 <= score <= 1.0


def test_query_similar_returns_song_dicts(collection, songs_by_id):
    results = query_similar(collection, songs_by_id, "upbeat pop", n_results=3)
    for song, _ in results:
        assert "title" in song
        assert "genre" in song


# ---------------------------------------------------------------------------
# rag_recommend (integration — requires sentence-transformers model)
# ---------------------------------------------------------------------------

def test_rag_recommend_respects_k(collection, songs_by_id):
    results = rag_recommend("something chill", songs_by_id, collection, k=5)
    assert len(results) <= 5


def test_rag_recommend_returns_at_most_catalog_size(collection, songs_by_id):
    results = rag_recommend("any music", songs_by_id, collection, k=100)
    assert len(results) <= len(songs_by_id)


def test_rag_recommend_sorted_descending(collection, songs_by_id):
    results = rag_recommend("slow acoustic folk music", songs_by_id, collection, k=10)
    scores = [score for _, score, _ in results]
    assert scores == sorted(scores, reverse=True)


def test_rag_recommend_score_in_range(collection, songs_by_id):
    results = rag_recommend("intense fast metal", songs_by_id, collection, k=10)
    for _, score, _ in results:
        assert 0.0 <= score <= 1.0


def test_rag_recommend_result_is_three_tuple(collection, songs_by_id):
    results = rag_recommend("happy pop song", songs_by_id, collection, k=1)
    assert len(results) == 1
    song, score, explanation = results[0]
    assert isinstance(song, dict)
    assert isinstance(score, float)
    assert isinstance(explanation, str)


def test_rag_recommend_jazz_query_surfaces_jazz(collection, songs_by_id):
    results = rag_recommend("laid back jazz coffee shop vibes", songs_by_id, collection, k=5)
    genres = [song["genre"] for song, _, _ in results]
    assert "jazz" in genres
