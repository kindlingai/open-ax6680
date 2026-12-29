# Changelog

## [0.2.1](https://github.com/kindlingai/open-ax8860/compare/v0.2.0...v0.2.1) (2026-12-29)


### Bug Fixes

* use only matches that the hardware can decode ([#17](https://github.com/kindlingai/open-ax8860/issues/17)) ([306f699](https://github.com/kindlingai/open-ax8860/commit/306f69958367dbfc8fb3face9bcf870f4cfc5f9b))

## [0.2.0](https://github.com/kindlingai/open-ax8860/compare/v0.1.2...v0.2.0) (2026-12-29)


### ⚠ BREAKING CHANGES

* **ax-tinyc:** MatMul has a format field in place of scale, and Stage has a scales field.

### Features

* **ax-tinyc:** compile matmuls with any batch size and with group scales ([#13](https://github.com/kindlingai/open-ax8860/issues/13)) ([759672e](https://github.com/kindlingai/open-ax8860/commit/759672e44b581ae6232140a81c99fd2fe992170e))
* **ax-tinyc:** join matmuls in one kernel ([#9](https://github.com/kindlingai/open-ax8860/issues/9)) ([8add6ad](https://github.com/kindlingai/open-ax8860/commit/8add6ad031c0930ef98c31f44ee6f0351d205bf7))

## [0.1.2](https://github.com/kindlingai/open-ax8860/compare/v0.1.1...v0.1.2) (2026-12-29)


### Features

* rename the crates to open-ax8860 ([#8](https://github.com/kindlingai/open-ax8860/issues/8)) ([33394c2](https://github.com/kindlingai/open-ax8860/commit/33394c29209648ce1678bdde25c352bd0a4eecc0))

## [0.1.1](https://github.com/kindlingai/open-ax6680/compare/v0.1.0...v0.1.1) (2026-12-29)


### Features

* publish the crates to crates.io ([#6](https://github.com/kindlingai/open-ax6680/issues/6)) ([c06edd7](https://github.com/kindlingai/open-ax6680/commit/c06edd7d7bce51d347e90338dff786fd8cdff8ae))

## 0.1.0 (2026-12-29)


### Features

* add axmodel LZ77 patcher, ax-sim, ax-prof SVG profiler, and 36B AX_ENGINE_Init ([5e51a83](https://github.com/kindlingai/open-ax6680/commit/5e51a8387c9e6f4011e7b860e79d80c4d860d596))
* **ax-tinyc:** add an assembly format and generate table-coded matmuls ([#2](https://github.com/kindlingai/open-ax6680/issues/2)) ([96aeb35](https://github.com/kindlingai/open-ax6680/commit/96aeb35375ffe99d501d38ffd0692733c4f4dfb1))
* compile W4A8 matmuls and simulate kernel timing ([#1](https://github.com/kindlingai/open-ax6680/issues/1)) ([d1e9ae2](https://github.com/kindlingai/open-ax6680/commit/d1e9ae21587f7fb4a706cda7a94ec8d9e88d8da2))
* initial ax-tinyc assembler/patcher and ax-bench runtime harness ([2b4bf3e](https://github.com/kindlingai/open-ax6680/commit/2b4bf3e55e7a1401b9a83b3098472029f1379bdf))
