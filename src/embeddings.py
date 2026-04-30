import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

_COLLECTION_NAME = "songs_v1"
_MODEL_NAME = "all-MiniLM-L6-v2"


def _energy_label(v: float) -> str:
    if v < 0.35: return "very low energy"
    if v < 0.55: return "low energy"
    if v < 0.70: return "moderate energy"
    if v < 0.85: return "high energy"
    return "very high energy"


def _acousticness_label(v: float) -> str:
    if v < 0.25: return "heavily produced sound"
    if v < 0.55: return "blended acoustic and produced sound"
    return "highly acoustic sound"


def _valence_label(v: float) -> str:
    if v < 0.30: return "dark and melancholic feel"
    if v < 0.55: return "neutral emotional tone"
    return "positive and uplifting feel"


def _danceability_label(v: float) -> str:
    if v < 0.45: return "not very danceable"
    if v < 0.65: return "moderately danceable"
    return "highly danceable"


def _tempo_label(v: float) -> str:
    if v < 75:  return "very slow tempo"
    if v < 95:  return "slow tempo"
    if v < 115: return "moderate tempo"
    if v < 135: return "fast tempo"
    return "very fast tempo"


def describe_song(song: dict) -> str:
    return (
        f"A {song['mood']} {song['genre']} song by {song['artist']} titled {song['title']}. "
        f"It has {_energy_label(song['energy'])}, {_acousticness_label(song['acousticness'])}, "
        f"{_valence_label(song['valence'])}, {_danceability_label(song['danceability'])}, "
        f"and {_tempo_label(song['tempo_bpm'])}."
    )


def build_or_load_index(songs: list, persist_dir: str) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=persist_dir)
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=_MODEL_NAME)
    collection = client.get_or_create_collection(
        name=_COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        collection.add(
            ids=[str(s["id"]) for s in songs],
            documents=[describe_song(s) for s in songs],
            metadatas=[{"song_id": s["id"]} for s in songs],
        )

    return collection


def query_similar(collection, songs_by_id: dict, query_text: str, n_results: int = 20) -> list:
    n = min(n_results, collection.count())
    results = collection.query(query_texts=[query_text], n_results=n)
    output = []
    for song_id_str, distance in zip(results["ids"][0], results["distances"][0]):
        semantic_score = max(0.0, 1.0 - float(distance))
        output.append((songs_by_id[int(song_id_str)], semantic_score))
    return output
