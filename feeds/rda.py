"""Read plain tables from an R data file without running any R code.

Only the parts of the format that a simple table needs are supported. Anything
else, including functions and environments, raises an error.
"""
from __future__ import annotations

import lzma
import struct
from typing import Any

from .http_client import ResponseTooLargeError, UnsafeContentError

MAX_BYTES = 64 * 1024 * 1024
# R type codes
NIL, SYMBOL, PAIRLIST, CHAR, INTEGER, REAL, STRING, LIST = 254, 1, 2, 9, 13, 14, 16, 19
REFERENCE = 255
NA_INTEGER = -(2**31)


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data, self.at, self.symbols = data, 0, []

    def take(self, count: int) -> bytes:
        if count < 0 or self.at + count > len(self.data):
            raise UnsafeContentError("R data ends too early")
        self.at += count
        return self.data[self.at - count : self.at]

    def integer(self) -> int:
        return struct.unpack(">i", self.take(4))[0]

    def pairs(self, flags: int) -> dict[str, Any]:
        """A linked list of named values, read without recursion along its length."""
        found = {}
        while flags & 0xFF == PAIRLIST:
            if flags & 0x200:
                self.item()
            name = self.item() if flags & 0x400 else ""
            found[name] = self.item()
            flags = self.integer()
        if flags & 0xFF != NIL:
            raise UnsafeContentError("Malformed list in R data")
        return found

    def item(self) -> Any:
        flags = self.integer()
        kind = flags & 0xFF
        if kind == NIL:
            return None
        if kind == PAIRLIST:
            return self.pairs(flags)
        if kind == SYMBOL:
            self.symbols.append(self.item())
            return self.symbols[-1]
        if kind == REFERENCE:
            index = (flags >> 8) or self.integer()
            if not 0 < index <= len(self.symbols):
                raise UnsafeContentError("Bad reference in R data")
            return self.symbols[index - 1]
        length = self.integer()
        if kind == CHAR:
            return None if length == -1 else self.take(length).decode("utf-8")
        if kind == INTEGER:
            values = [None if v == NA_INTEGER else v for v in struct.unpack(f">{length}i", self.take(4 * length))]
        elif kind == REAL:
            values = [None if v != v else v for v in struct.unpack(f">{length}d", self.take(8 * length))]
        elif kind in (STRING, LIST):
            if not 0 <= length <= len(self.data):
                raise UnsafeContentError("Bad length in R data")
            values = [self.item() for _ in range(length)]
        else:
            raise UnsafeContentError(f"Unsupported R type {kind}")
        extra = self.pairs(self.integer()) if flags & 0x200 else {}
        if "levels" in extra:
            values = [None if v is None else extra["levels"][v - 1] for v in values]
        if "names" in extra and kind == LIST:
            return dict(zip(extra["names"], values, strict=True))
        return values


def read_tables(archive: bytes) -> dict[str, dict[str, list[Any]]]:
    """Return {table: {column: values}} from an xz-compressed .rda file."""
    decoder = lzma.LZMADecompressor(memlimit=256 * 1024 * 1024)
    try:
        data = decoder.decompress(archive, MAX_BYTES)
    except lzma.LZMAError as exc:
        raise UnsafeContentError(f"Invalid R data archive: {exc}") from None
    if not decoder.eof:
        raise ResponseTooLargeError("R data exceeds the size limit or is cut short")
    if not data.startswith(b"RDX2\nX\n"):
        raise UnsafeContentError("Unsupported R data version")
    reader = _Reader(data)
    reader.take(7 + 12)  # magic and three version numbers
    tables = reader.item()
    if not isinstance(tables, dict):
        raise UnsafeContentError("Expected named tables in R data")
    return tables
