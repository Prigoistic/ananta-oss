"""
Code Tokenizer for HMTT.

Regex lexer. The fence's language tag selects the comment syntax and the multi-character
operators; an unknown or missing tag gets no comments and the operators of every supported
language. Concatenating the pieces reproduces the input, including whitespace and indentation.
"""

import keyword
import re
from typing import Dict, FrozenSet, List, Sequence

_PYTHON_OPERATORS = frozenset(
    {
        "!=", "%=", "&=", "**", "**=", "*=", "+=", "-=", "->", "...", "//", "//=",
        "/=", ":=", "<<", "<<=", "<=", "==", ">=", ">>", ">>=", "@=", "^=", "|=",
    }
)
_C_FAMILY_OPERATORS = frozenset(
    {
        "!=", "!==", "%=", "&&", "&&=", "&=", "**", "**=", "*=", "++", "+=", "--", "-=",
        "->", "...", "/=", "::", ":=", "<<", "<<=", "<=", "<=>", "==", "===", "=>", ">=",
        ">>", ">>=", ">>>", ">>>=", "?.", "??", "??=", "^=", "|=", "||", "||=",
    }
)


def _lexer(comments: Sequence[str], operators: FrozenSet[str]) -> re.Pattern:
    rules = [
        r"\s+",
        *comments,
        r'"(?:\\.|[^"\\])*(?:"|\\)?',
        r"'(?:\\.|[^'\\])*(?:'|\\)?",
        r"0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|\d+\.?\d*(?:[eE][+-]?\d+)?",
        r"[a-zA-Z_]\w*",
        *(re.escape(op) for op in sorted(operators, key=lambda op: (-len(op), op))),
        r".",
    ]
    return re.compile("|".join(f"(?:{rule})" for rule in rules), re.DOTALL)


_PYTHON = _lexer([r"#[^\r\n]*"], _PYTHON_OPERATORS)
_C_FAMILY = _lexer([r"//[^\r\n]*", r"/\*.*?(?:\*/|\Z)"], _C_FAMILY_OPERATORS)
_UNKNOWN = _lexer([], _PYTHON_OPERATORS | _C_FAMILY_OPERATORS)
_LEXERS: Dict[str, re.Pattern] = {
    **dict.fromkeys(("python", "py", "python3", "py3"), _PYTHON),
    **dict.fromkeys(
        (
            "c", "h", "cpp", "c++", "cc", "hpp", "cs", "csharp", "c#", "java", "kotlin", "kt",
            "scala", "swift", "go", "golang", "rust", "rs", "javascript", "js", "jsx",
            "typescript", "ts", "tsx", "dart",
        ),
        _C_FAMILY,
    ),
}


class CodeTokenizer:
    """
    Splits code into whitespace runs, comments, string literals, numbers, identifiers,
    operators (longest match first) and single characters.
    """

    def tokenize(self, code_text: str, language: str = "") -> List[str]:
        return _LEXERS.get(language.lower(), _UNKNOWN).findall(code_text)

    def is_keyword(self, token: str) -> bool:
        return keyword.iskeyword(token)

    def is_identifier(self, token: str) -> bool:
        return re.match(r"^[a-zA-Z_]\w*$", token) is not None and not keyword.iskeyword(token)

    def is_literal(self, token: str) -> bool:
        if re.match(r"^-?\d+\.?\d*$", token):
            return True
        if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
            return True
        return token in ("true", "false", "null", "nil", "True", "False", "None", "NULL")
