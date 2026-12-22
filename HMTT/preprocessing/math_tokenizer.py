"""
Math Tokenizer for HMTT.

Structure-aware LaTeX tokenizer that splits math into atomic units
without rendering or encoding - purely symbolic splitting.
"""

import re
from typing import List


class MathTokenizer:
    """
    Structure-aware LaTeX tokenizer for mathematical expressions.

    Pieces: LaTeX commands, numbers, variables with sub/superscripts, braced groups,
    brackets, operators and whitespace runs. Concatenating the pieces reproduces the input.
    """

    COMMAND_PATTERN = re.compile(r"\\[a-zA-Z]+")
    WHITESPACE_PATTERN = re.compile(r"\s+")

    def tokenize(self, math_text: str) -> List[str]:
        tokens = []
        i = 0

        while i < len(math_text):
            if math_text[i].isspace():
                space = self.WHITESPACE_PATTERN.match(math_text, i)
                tokens.append(space.group(0))
                i = space.end()
                continue

            if math_text[i] == '\\':
                cmd_match = self.COMMAND_PATTERN.match(math_text, i)
                end = cmd_match.end() if cmd_match else min(i + 2, len(math_text))
                tokens.append(math_text[i:end])
                i = end
                continue

            # Numbers (including decimals and scientific notation)
            if math_text[i].isdigit():
                num_match = re.match(r'\d+\.?\d*(?:[eE][+-]?\d+)?', math_text[i:])
                if num_match:
                    tokens.append(num_match.group(0))
                    i += num_match.end()
                    continue

            # Variable with subscript/superscript
            if math_text[i].isalpha():
                var_token = math_text[i]
                i += 1

                # Check for subscript or superscript
                while i < len(math_text) and math_text[i] in '_^':
                    var_token += math_text[i]
                    i += 1

                    # Handle braced subscript/superscript
                    if i < len(math_text) and math_text[i] == '{':
                        brace_content, end_idx = self._extract_braced_content(math_text, i)
                        var_token += brace_content
                        i = end_idx
                    # Handle single character subscript/superscript
                    elif i < len(math_text) and (math_text[i].isalnum() or math_text[i] in '+-'):
                        var_token += math_text[i]
                        i += 1

                tokens.append(var_token)
                continue

            # Braced groups {content}
            if math_text[i] == '{':
                brace_content, end_idx = self._extract_braced_content(math_text, i)
                tokens.append(brace_content)
                i = end_idx
                continue

            # Parentheses and brackets (individual tokens)
            if math_text[i] in '()[]':
                tokens.append(math_text[i])
                i += 1
                continue

            # Multi-character operators
            if i + 1 < len(math_text):
                two_char = math_text[i:i+2]
                if two_char in ['==', '!=', '<=', '>=', '<<', '>>', '**', '||', '&&']:
                    tokens.append(two_char)
                    i += 2
                    continue

            # Single character operators and symbols
            if math_text[i] in '+-*/=<>!&|~^,%:;':
                tokens.append(math_text[i])
                i += 1
                continue

            # Any other character
            tokens.append(math_text[i])
            i += 1

        return tokens

    def _extract_braced_content(self, text: str, start: int) -> tuple[str, int]:
        """
        Extract content within braces, handling nested braces.

        Args:
            text: Full text
            start: Index of opening brace

        Returns:
            Tuple of (braced content including braces, index after closing brace)
        """
        if text[start] != '{':
            return '', start

        depth = 0
        i = start

        while i < len(text):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    return text[start:i+1], i + 1
            elif text[i] == '\\' and i + 1 < len(text):
                # Skip escaped characters
                i += 1
            i += 1

        # Unclosed brace
        return text[start:], len(text)

    def is_atomic(self, token: str) -> bool:
        """
        Check if a token should be treated as atomic (never split).

        Args:
            token: Token string

        Returns:
            True if token is atomic
        """
        # LaTeX commands are atomic
        if token.startswith('\\'):
            return True

        # Numbers are atomic
        if re.match(r'^\d+\.?\d*(?:[eE][+-]?\d+)?$', token):
            return True

        # Variables with subscripts/superscripts are atomic
        if re.match(r'^[a-zA-Z][_^{}\w()+-]*$', token):
            return True

        return False
