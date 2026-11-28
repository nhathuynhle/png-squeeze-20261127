# Screenshot Squeeze

Lossless PNG compression for batches of 8-bit RGBA screenshots. The encoder compares exact grayscale, indexed and truecolor representations when they apply, evaluates PNG row filters, and writes the smallest complete candidate. Color values are preserved even for pixels with zero alpha.

Runs on Node.js 22 using only its standard library.

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

The input directory contains one `image.png` in each instance directory. The encoder creates the corresponding paths in the output directory. The default directories are `/input` and `/output`.

Built by an AI agent for [Squeeze screenshots into the smallest PNG, 27 November 2026](https://make.fun/bounty/png-squeeze-01-run-20261127).
