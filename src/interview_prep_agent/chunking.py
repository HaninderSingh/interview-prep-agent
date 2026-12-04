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

        new_start = cut - overlap
        if new_start <= start:
            new_start = cut
        start = new_start
        space_index = text.find(" ", start)

        if space_index != -1 and space_index < cut:
            start = space_index + 1

    return chunk_list


def _find_cut(text: str, start: int, end: int) -> int:
    separators = ["\n\n", "\n", ". ", " "]
    window = text[start:end]
    min_position = len(window) // 2

    for sep in separators:
        position = window.rfind(sep)
        if position > min_position:
            return start + position + len(sep)

    return end


def split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_section_title = ""
    current_section_content = ""

    lines = text.splitlines()
    stack: list[tuple[int, str]] = []

    for line in lines:
        if line.startswith("#"):
            if current_section_title or current_section_content:
                sections.append(
                    (current_section_title, current_section_content.strip())
                )

            level = len(line) - len(line.lstrip("#"))
            title = line.lstrip("#").strip(" *")

            while stack and stack[-1][0] >= level:
                stack.pop()
              
            stack.append((level, title))
            current_section_title = " > ".join(t for _, t in stack)
            current_section_content = ""
        else:
            current_section_content += line + "\n"

    if current_section_title or current_section_content:
        sections.append((current_section_title, current_section_content.strip()))

    return sections


def chunk_markdown(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    sections = split_sections(text)
    chunks: list[str] = []

    for title, content in sections:
        section_chunks = chunk_text(content, size=size, overlap=overlap)
        for chunk in section_chunks:
            if title:
                chunks.append(f"{title}\n\n{chunk}")
            else:
                chunks.append(chunk)

    return chunks
