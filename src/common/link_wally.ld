OUTPUT_ARCH("riscv")
ENTRY(_start)

/* CV-Wally rv64imc config: 8 MB DTIM/IROM at 0x80000000 (DTIM_RANGE = 0x7FFFFF); the stack must stay inside it. */
MEMORY
{
  RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 8M
}

SECTIONS
{
  . = ORIGIN(RAM);
  .text.init : { *(.text.init) } > RAM
  .text      : { *(.text*) } > RAM
  .rodata    : { *(.rodata*) } > RAM
  .data      : { *(.data*) } > RAM
  .tohost    : { *(.tohost) } > RAM
  .fromhost  : { *(.fromhost) } > RAM
  .bss       : { *(.bss*) *(COMMON) } > RAM

  . = ALIGN(16);
  _stack_top = ORIGIN(RAM) + LENGTH(RAM);
}
