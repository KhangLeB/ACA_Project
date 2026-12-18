#!/usr/bin/env python3
"""Convert a bare-metal RV64 ELF into the files the CV-Wally testbench loads.

Writes next to the ELF:  <elf>.memfile (64-bit hex words), <elf>.objdump.addr, <elf>.objdump.lab.
Replaces Wally's elf2hex/extractFunctionRadix.sh, which need riscv64-unknown-elf-* tool names and uv.
"""
import os
import subprocess
import sys
import tempfile

GCC_BIN = os.path.expanduser("~/riscv-tools/xpack-riscv-none-elf-gcc-14.2.0-3/bin")
OBJCOPY = os.path.join(GCC_BIN, "riscv-none-elf-objcopy")
NM = os.path.join(GCC_BIN, "riscv-none-elf-nm")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: elf2memfile.py <elf>")
    elf = sys.argv[1]

    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        subprocess.run([OBJCOPY, elf, "-O", "binary", tmp.name], check=True)
        data = open(tmp.name, "rb").read()
    data += b"\0" * (-len(data) % 8)
    with open(elf + ".memfile", "w") as out:
        for i in range(0, len(data), 8):
            out.write(data[i:i + 8][::-1].hex() + "\n")

    syms = subprocess.run([NM, "-n", elf], check=True, capture_output=True, text=True).stdout.splitlines()
    syms = [s.split() for s in syms]
    syms = [s for s in syms if len(s) == 3 and s[1] not in "aAUvw"]
    with open(elf + ".objdump.addr", "w") as f:
        f.write("".join(s[0] + "\n" for s in syms))
    with open(elf + ".objdump.lab", "w") as f:
        f.write("".join(s[2] + "\n" for s in syms))


if __name__ == "__main__":
    main()
