# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Writes a broken copy of a blob for the decoder's error tests.

Two kinds of change, each to one named section of an ELF64 little endian
file:

    mutate_blob.py IN OUT SECTION header FIELD VALUE
        sets a section header field: size, link, info or entsize;
    mutate_blob.py IN OUT SECTION rela ENTRY FIELD VALUE
        sets a field of one entry of a SHT_RELA section: offset or symbol.

Nothing else changes, so each copy differs from the fixture in one place.
"""

from __future__ import annotations

import struct
import sys

HEADER_FIELDS = {
    "size": (32, "<Q"),
    "link": (40, "<I"),
    "info": (44, "<I"),
    "entsize": (56, "<Q"),
}


def main(argv: list[str]) -> int:
    src, dst, section, mode, *rest = argv
    data = bytearray(open(src, "rb").read())
    shoff = struct.unpack_from("<Q", data, 40)[0]
    count, names = struct.unpack_from("<HH", data, 60)
    strtab = struct.unpack_from("<Q", data, shoff + 64 * names + 24)[0]
    for index in range(count):
        at = shoff + 64 * index
        name_at = strtab + struct.unpack_from("<I", data, at)[0]
        name = data[name_at : data.index(0, name_at)].decode("ascii")
        if name == section:
            break
    else:
        raise SystemExit(f"no section {section}")
    if mode == "header":
        field, value = rest
        offset, fmt = HEADER_FIELDS[field]
        struct.pack_into(fmt, data, at + offset, int(value, 0))
    elif mode == "rela":
        entry, field, value = rest
        body = struct.unpack_from("<Q", data, at + 24)[0] + 24 * int(entry)
        if field == "offset":
            struct.pack_into("<Q", data, body, int(value, 0))
        elif field == "symbol":
            info = struct.unpack_from("<Q", data, body + 8)[0]
            struct.pack_into(
                "<Q", data, body + 8, (int(value, 0) << 32) | (info & 0xFFFFFFFF)
            )
        else:
            raise SystemExit(f"unknown relocation field {field}")
    else:
        raise SystemExit(f"unknown mode {mode}")
    open(dst, "wb").write(data)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
