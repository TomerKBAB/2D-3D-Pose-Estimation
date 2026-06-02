# Heightmaps

## Runtime loading

`Terrain` (`core/terrain.py`) accepts an optional path (CLI via `main.py` or
`HEIGHTMAP_PATH` environment variable).

| Format | How it is read |
|--------|----------------|
| **None / missing file** | Procedural multi-octave noise grid (default 128×128) |
| **`.raw`** | Flat `uint8` row-major; width/height inferred as square from byte count unless `raw_width` / `raw_height` passed to constructor |
| **PNG, BMP, …** | `cv2.imread` grayscale, normalized to [0, 1] |

Heights are scaled by `scale_y` (default 8.0); horizontal spacing uses `scale_xz`
(default 0.25).

## Bundled samples (`maps/`)

Example PNG heightmaps shipped with the repo:

- `north_israel.png`
- `hmap_*.png` (tile-style names)

Run with:

```bash
python main.py maps/north_israel.png
```

## Generating a RAW file

`utils/generate_heightmap.py` writes synthetic terrain:

```bash
python utils/generate_heightmap.py [output.raw] [size]
```

- **output.raw** — path (default `heightmap.raw`)
- **size** — square side in pixels (default 256)

Output is `size × size` bytes, `uint8`, row-major. A PNG preview is written alongside
when the script completes.

## RAW format summary

- 8-bit grayscale, one byte per height sample.
- Row-major: row 0 first, then row 1, …
- For non-square RAW, pass dimensions into `Terrain(..., raw_width=, raw_height=)`
  in code (CLI only passes the path today; square files are the common case).
