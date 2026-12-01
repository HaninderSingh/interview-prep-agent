def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:

    start = 0
    chunk_list: list[str] = []

    while start < len(text):
        end = start + size

        if end >= len(text):
            chunk_list.append(text[start:])
            break

        cut = _find_cut(text, start, end)
        chunk = text[start:cut]
        chunk_list.append(chunk)

        start = cut - overlap
        space_index = text.find(" ", start)

        if space_index != -1 and space_index < cut:
            start = space_index + 1

    return chunk_list


def _find_cut(text: str, start: int, end: int) -> int:
    separators = ["\n\n", "\n", ". ", " "]
    window = text[start:end]
    min_position = len(window) // 2  # window ke aadhe se aage hona chahiye

    for sep in separators:
        position = window.rfind(sep)
        if position > min_position:
            return start + position + len(sep)

    return end
