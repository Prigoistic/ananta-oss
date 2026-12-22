"""Check a single UTF-8 JSON request on standard input."""

import json
import sys

from .checker import _result, check_request
from .polynomial import MAX_INPUT_BITS, LimitExceeded

MAX_BYTES = 1_048_576


def _object(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError("duplicate JSON key")
        record[key] = value
    return record


def _integer(text):
    if len(text.lstrip("-")) > len(str(1 << MAX_INPUT_BITS)):
        raise LimitExceeded("integer too large")
    return int(text)


def _reject_float(text):
    raise ValueError("use only integers and rational pairs")


def main():
    data = sys.stdin.buffer.read(MAX_BYTES + 1)
    try:
        if len(data) > MAX_BYTES:
            raise LimitExceeded("request exceeds 1 MiB")
        request = json.loads(data.decode("utf-8"), object_pairs_hook=_object,
                             parse_int=_integer, parse_float=_reject_float,
                             parse_constant=_reject_float)
        result = check_request(request)
    except (LimitExceeded, RecursionError) as exc:
        result = _result("RESOURCE_LIMIT", "request.limit", reason=str(exc))
    except ValueError as exc:
        result = _result("MALFORMED", "request.json", reason=str(exc))
    print(json.dumps(result, sort_keys=True))
    return {"CHECKED": 0, "MALFORMED": 2, "RESOURCE_LIMIT": 3}.get(result["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
