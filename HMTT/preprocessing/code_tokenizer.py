"""
Code Tokenizer for HMTT.

Regex-based code tokenizer. Concatenating the pieces reproduces the input,
including whitespace and indentation.
"""

import keyword
import re
from typing import List


class CodeTokenizer:
    """
    Splits code into identifiers, keywords, operators, literals, comments,
    punctuation and whitespace runs.
    """

    WHITESPACE_PATTERN = re.compile(r"\s+")

    def tokenize(self, code_text: str) -> List[str]:
        tokens = []
        i = 0

        while i < len(code_text):
            if code_text[i].isspace():
                space = self.WHITESPACE_PATTERN.match(code_text, i)
                tokens.append(space.group(0))
                i = space.end()
                continue

            # String literals (double quotes)
            if code_text[i] == '"':
                string_end = self._find_string_end(code_text, i, '"')
                tokens.append(code_text[i:string_end])
                i = string_end
                continue

            # String literals (single quotes)
            if code_text[i] == "'":
                string_end = self._find_string_end(code_text, i, "'")
                tokens.append(code_text[i:string_end])
                i = string_end
                continue

            # Comments (single line)
            if code_text[i:i+2] in ['//', '#']:
                comment_end = code_text.find('\n', i)
                if comment_end == -1:
                    comment_end = len(code_text)
                tokens.append(code_text[i:comment_end])
                i = comment_end
                continue

            # Comments (multi-line)
            if code_text[i:i+2] == '/*':
                comment_end = code_text.find('*/', i + 2)
                if comment_end == -1:
                    comment_end = len(code_text)
                else:
                    comment_end += 2
                tokens.append(code_text[i:comment_end])
                i = comment_end
                continue

            # Numbers (including hex, binary, floats)
            if code_text[i].isdigit():
                num_match = re.match(
                    r'0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|\d+\.?\d*(?:[eE][+-]?\d+)?',
                    code_text[i:]
                )
                if num_match:
                    tokens.append(num_match.group(0))
                    i += num_match.end()
                    continue

            # Identifiers and keywords
            if code_text[i].isalpha() or code_text[i] == '_':
                ident_match = re.match(r'[a-zA-Z_]\w*', code_text[i:])
                if ident_match:
                    token = ident_match.group(0)
                    tokens.append(token)
                    i += ident_match.end()
                    continue

            # Multi-character operators
            if i + 2 < len(code_text):
                three_char = code_text[i:i+3]
                if three_char in ['===', '!==', '>>>', '<<=', '>>=', '**=', '//=']:
                    tokens.append(three_char)
                    i += 3
                    continue

            if i + 1 < len(code_text):
                two_char = code_text[i:i+2]
                if two_char in ['==', '!=', '<=', '>=', '<<', '>>', '&&', '||',
                               '++', '--', '+=', '-=', '*=', '/=', '%=', '&=',
                               '|=', '^=', '->', '=>', '::']:
                    tokens.append(two_char)
                    i += 2
                    continue

            # Single character operators and punctuation
            if code_text[i] in '+-*/%=<>!&|^~()[]{}.,;:?@#$`\\':
                tokens.append(code_text[i])
                i += 1
                continue

            # Any other character
            tokens.append(code_text[i])
            i += 1

        return tokens

    def _find_string_end(self, text: str, start: int, quote: str) -> int:
        """
        Find the end of a string literal, handling escape sequences.

        Args:
            text: Full text
            start: Index of opening quote
            quote: Quote character (' or ")

        Returns:
            Index after closing quote
        """
        i = start + 1

        while i < len(text):
            if text[i] == '\\' and i + 1 < len(text):
                # Skip escaped character
                i += 2
            elif text[i] == quote:
                return i + 1
            else:
                i += 1

        # Unclosed string
        return len(text)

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
