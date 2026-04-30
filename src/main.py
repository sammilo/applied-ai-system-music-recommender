import os
import sys

# Ensure src/ is on sys.path so plain imports work regardless of invocation method
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from recommender import load_songs
from embeddings import build_or_load_index
from rag_recommender import rag_recommend

_ROOT       = os.path.dirname(_SRC_DIR)
_SONGS_CSV  = os.path.join(_ROOT, "data", "songs.csv")
_CHROMA_DIR = os.path.join(_ROOT, "chroma_db")


def main() -> None:
    print("Loading song catalog...")
    songs = load_songs(_SONGS_CSV)
    songs_by_id = {s["id"]: s for s in songs}

    print("Building / loading vector index (downloads ~80 MB model on first run)...")
    collection = build_or_load_index(songs, persist_dir=_CHROMA_DIR)

    print("\n" + "=" * 60)
    print("  Music Recommender — Natural Language Search")
    print("  Describe the music you're in the mood for.")
    print("  Type 'quit' to exit.")
    print("=" * 60)

    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "q", "exit"):
            print("Goodbye!")
            break

        results = rag_recommend(query, songs_by_id, collection, k=10)

        print(f"\nTop {len(results)} recommendations:\n")
        for i, (song, score, explanation) in enumerate(results, 1):
            print(f"  {i:2}. {song['title']} — {song['artist']}")
            print(f"      Score: {score:.3f}  |  Genre: {song['genre']}  |  Mood: {song['mood']}")
            print(f"      {explanation}")


if __name__ == "__main__":
    main()
