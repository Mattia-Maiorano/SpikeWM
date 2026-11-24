import re
import sys
from pathlib import Path


def clean_latex_to_markdown(tex: str) -> str:
    # 1. Remove LaTeX comments (unescaped %)
    tex = re.sub(r"(?<!\\)%.*", "", tex)

    # 2. Extract only the document body if \begin{document} exists (drops preamble bloat)
    body_match = re.search(
        r"\\begin\{document\}(.*?)\\end\{document\}", tex, flags=re.DOTALL
    )
    if body_match:
        tex = body_match.group(1)

    # 3. Replace bulky TikZ diagrams with a lightweight placeholder
    tex = re.sub(
        r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}",
        "\n[Diagram omitted]\n",
        tex,
        flags=re.DOTALL,
    )

    # 4. Normalize display and inline math delimiters
    tex = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", tex, flags=re.DOTALL)
    tex = re.sub(r"\\\((.*?)\\\)", r"$\1$", tex, flags=re.DOTALL)
    tex = re.sub(
        r"\\begin\{(equation|align|gather)\*?\}(.*?)\\end\{\1\*?\}",
        r"$$\2$$",
        tex,
        flags=re.DOTALL,
    )

    # 5. Convert section headers
    tex = re.sub(r"\\section\*?\{([^{}]*)\}", r"\n# \1\n", tex)
    tex = re.sub(r"\\subsection\*?\{([^{}]*)\}", r"\n## \1\n", tex)
    tex = re.sub(r"\\subsubsection\*?\{([^{}]*)\}", r"\n### \1\n", tex)
    tex = re.sub(r"\\paragraph\*?\{([^{}]*)\}", r"\n**\1** ", tex)

    # 6. Convert basic inline text formatting
    tex = re.sub(r"\\textbf\{([^{}]*)\}", r"**\1**", tex)
    tex = re.sub(r"\\(?:textit|emph)\{([^{}]*)\}", r"*\1*", tex)
    tex = re.sub(r"\\texttt\{([^{}]*)\}", r"`\1`", tex)

    # 7. Convert lists
    tex = re.sub(r"\\begin\{(itemize|enumerate)\}(\[[^\]]*\])?", "", tex)
    tex = re.sub(r"\\end\{(itemize|enumerate)\}", "", tex)
    tex = re.sub(r"^\s*\\item\s*", "- ", tex, flags=re.MULTILINE)

    # 8. Strip metadata/layout macros that add token bloat without meaning
    tex = re.sub(r"\\(label|ref|eqref|pageref|vspace|hspace)\*?\{[^{}]*\}", "", tex)
    tex = re.sub(r"\\cite[a-zA-Z]*\*?(\[[^\]]*\])?\{([^{}]*)\}", r"[\2]", tex)
    tex = re.sub(
        r"\\(maketitle|tableofcontents|newpage|clearpage|noindent|centering|hline|toprule|midrule|bottomrule)\b",
        "",
        tex,
    )

    # 9. Unwrap common structural environments while keeping their inner text
    tex = re.sub(r"\\begin\{(abstract|quote|quotation|center|figure|table)\*?\}(\[[^\]]*\])?", "", tex)
    tex = re.sub(r"\\end\{(abstract|quote|quotation|center|figure|table)\*?\}", "", tex)
    tex = re.sub(r"\\caption\{([^{}]*)\}", r"\n*Caption: \1*\n", tex)

    # 10. Clean up excessive whitespace and blank lines
    tex = re.sub(r"[ \t]+", " ", tex)
    tex = re.sub(r"\n\s*\n\s*\n+", "\n\n", tex)

    return tex.strip() + "\n"


def convert_file(input_path: str, output_path: str | None = None) -> Path:
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")

    dst = Path(output_path) if output_path else src.with_suffix(".md")
    raw_tex = src.read_text(encoding="utf-8")
    cleaned_md = clean_latex_to_markdown(raw_tex)
    dst.write_text(cleaned_md, encoding="utf-8")

    reduction = 100 * (1 - len(cleaned_md) / max(len(raw_tex), 1))
    print(f"Saved: {dst} ({reduction:.1f}% size reduction)")
    return dst


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tex2md.py input.tex [output.md]")
        sys.exit(1)

    in_file = sys.argv[1]
    out_file = sys.argv[2] if len(sys.argv) > 2 else None
    convert_file(in_file, out_file)
