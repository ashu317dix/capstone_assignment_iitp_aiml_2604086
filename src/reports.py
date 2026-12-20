import os


def update_section(path, name, lines):
    """Replace or add one named section in a Markdown report, leaving the rest alone."""
    start, end = f"<!-- {name} start -->", f"<!-- {name} end -->"
    block = "\n".join([start, *lines, end])
    text = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    if start in text and end in text:
        text = text.split(start)[0] + block + text.split(end)[1]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)