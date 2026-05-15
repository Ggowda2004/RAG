"""Process-wide registry of candidate slugs (from resume filenames) for retrieval filters."""

known_candidates: set[str] = set()


def register_candidate(name: str) -> None:
    if name:
        known_candidates.add(name.strip().lower())


def candidate_list() -> list[str]:
    return sorted(known_candidates)


def clear_candidates() -> None:
    known_candidates.clear()
