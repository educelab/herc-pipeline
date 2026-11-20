#!/usr/bin/env python3
"""TEST ONLY: stage PHerc 118's tiled MSI IR groups for `submit_registration_set_test.py`.

Built for PHerc 118's MSI constituent images, whose layout is

    <root>/Bod05b+PHerc118c04-IR/Bod05b+PHerc118c04+0850(40)a/
        Bod05b+PHerc118c04a+x01y01+0850(40)e0750g18b-0500+d050818t110826+f8T180.tif

i.e. one folder per cornice and modality, one subfolder per band, filter and
pass, and in it a grid of overlapping tiles. Everything that matters is in the
*tile's* filename -- cornice, pass, grid position, band, filter -- and the
folder names carry typos (``Bod05v``, ``Pherc``), so only filenames are read.

Each (cornice, band, filter, pass) is one **group** and becomes one
``pgs-localize-set`` run. They are never mixed: the run solves one shared
intrinsic, and a different filter or pass may have been focused differently.
Passes ``a`` and ``b`` stay apart for the same reason, although on c04 they
image the same grid positions at different exposures.

``--recon-root`` fills ``cornices.tsv`` from a folder of packaged pgs-recon
runs, ``PHerc118aPz04_recon_20260919_192026/`` and the like. Each MSI cornice
``cNN`` is taken to be the run named ``PzNN``; the newest run wins when a
cornice has several. The reference mesh is the run's ``*_IR940.obj``. Cells
already filled in are never overwritten, so a hand edit (a different run or
mesh) survives re-staging.

**Queued by ``submit_registration_set_test.py``, not here.** This only stages;
the jobs are queued by the same submitter as every other view-set test, so
they get its cluster profiles, overlay handling, ``--dry-run``, per-job
``run_record.json`` and batch record. That submitter expects
``<root>/<scroll>/ConstituentImages/`` and ``Registration/``, with a cornice
token in each path, and queues one job per (scroll, cornice). Its folder names
and token rule are imported from it rather than restated, so the tree cannot
drift from what it reads. So ``registration_root/`` is built in exactly that shape,
with one *scroll* per band group -- ``PHerc118-0850-40-a`` -- which keeps every
group its own job, named ``PHerc118-0850-40-a_Cr04``. It holds only symlinks:
to the staged PNGs, and to each cornice's IR940 mesh with its ``.mtl`` and
texture. A cornice with no mesh gets no ``Registration/CrNN/``, and the
submitter lists it as skipped.

RGB groups (``Red``/``Grn``/``Blu``) are skipped: matching them against the
IR940 reference is the untested path.

What it writes under ``--output``:

    start.cam                            starting K for every run (no EXIF focal)
    cornices.tsv                         per cornice: its reconstruction and mesh
    Cr04/0850-40-a/images/Cr04_0850-40-a_x01y01.png   8-bit, one per tile
    Cr04/0850-40-a/stage.json            sources, stretch, so a re-run can skip it
    registration_root/PHerc118-0850-40-a/
        ConstituentImages/Cr04/*.png     -> the staged tiles
        Registration/Cr04/*_IR940.obj    -> the cornice's mesh (+ .mtl, texture)

Tiles are renamed to a stem with no ``+``/``()`` (it becomes a directory and
file name all through the run's outputs); ``stage.json`` maps each back to its
source. They are written as 8-bit PNG with one linear stretch per group, so
tiles in a group stay comparable to each other. The calibrations are valid for
the original 16-bit TIFFs too: the pixel grid is unchanged.

The source TIFFs declare ``Compression = 0``, which is not a TIFF compression
value, so libtiff -- and with it OpenCV and OpenMVG -- refuses to decode them.
They are in fact uncompressed, one strip each, so they are read here straight
from the strip (:func:`read_tile`). That is also why the run must use the staged
PNGs and never the originals.

Tiles that cannot be used are *excluded* and listed, not fatal: an empty or
partly copied file, or a tile whose stored size is not the set's. A group keeps
its other tiles.

Two Cr09 ``0900(LL)b`` tiles, x04y04 and x04y05, were opened in Photoshop CS5
in January 2019, turned 90 degrees counter-clockwise and saved again (2048x2032;
the file records the software, not the turn). :data:`UNROTATE` turns them back,
so they are staged rather than excluded. The direction was measured: turned 90
degrees clockwise, each correlates at r 0.97-0.99 with the same grid position
in 0900(40)b, 0950(40)b and 0900(LL)a, and at r -0.6-0.2 the other way. The
resave moved no pixel value by more than 2 counts of 65535 (Photoshop's
15-bit working depth), far below one step of the 8-bit staging.

A tile whose orientation tag asks a reader to rotate or flip it is excluded
too: staging copies the stored pixels and drops the tag, so it would be staged
in a frame nobody intended. (None of PHerc 118's do.)

``--check`` parses, groups and validates from the TIFF headers alone. Converting
needs numpy, imported only then; the PNGs are written with ``zlib``.
"""
import argparse
import json
import re
import statistics
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

# Flat imports, as the rest of pipeline/ does: the submitter's own layout.
from submit_registration_set_test import (IMAGES_SUBDIR, MESHES_SUBDIR,
                                          cornice_tokens)

#: A tile's filename. ``band`` is four digits for IR, a colour name for RGB.
TILE = re.compile(
    r'^(?P<object>.+?)c(?P<cornice>\d+)(?P<pass_>[ab])'
    r'\+x(?P<x>\d+)y(?P<y>\d+)'
    r'\+(?P<band>[0-9]{4}|[A-Za-z]+)\((?P<filter>[A-Za-z0-9]+)\)'
    r'(?P<rest>.*)\.tiff?$', re.IGNORECASE)

#: Percentiles of each tile that set its group's stretch: the group's black
#: and white points are the median over its tiles of these.
LOW_PCT, HIGH_PCT = 0.5, 99.5

#: Every ``n``-th pixel along each axis is enough for the percentiles.
SUBSAMPLE = 7

#: A starting focal of this many image widths, when none is known (README,
#: ``pgs-localize-set``'s *What you need*). Only a starting value: the joint
#: adjustment keeps it when the tilt cannot determine focal, and solves the
#: distortion either way.
FOCAL_WIDTHS = 2.5

STAGE_VERSION = 1

#: Tiles stored turned, as ``(cornice, group, x, y): k``: ``numpy.rot90(img,
#: k)`` restores them (k=3 is 90 degrees clockwise). Measured, not guessed --
#: see the module docstring. Applied only to a tile still stored with its
#: width and height swapped, so a correctly oriented replacement is left alone.
UNROTATE = {
    ('Cr09', '0900-LL-b', 4, 4): 3,
    ('Cr09', '0900-LL-b', 4, 5): 3,
}


class Tile(NamedTuple):
    source: Path
    cornice: str   # 'Cr04'
    band: str      # '0850'
    filter: str    # '40'
    pass_: str     # 'a'
    x: int
    y: int
    turns: int = 0  # numpy.rot90's k that restores the stored pixels

    @property
    def group(self) -> str:
        return f'{self.band}-{self.filter}-{self.pass_}'

    @property
    def stem(self) -> str:
        return f'{self.cornice}_{self.group}_x{self.x:02d}y{self.y:02d}'


class TiffHeader(NamedTuple):
    width: int
    height: int
    bits: int
    samples: int
    compression: int
    strip_offset: int
    strip_bytes: int
    little_endian: bool
    orientation: Optional[int] = None  # TIFF tag 274, None if absent


def tiff_header(path: Path) -> TiffHeader:
    """The first IFD's layout fields. Raises ``ValueError`` on anything this
    reader does not handle: it is only for one-strip uncompressed greyscale."""
    with open(path, 'rb') as f:
        head = f.read(8)
        if len(head) < 8:
            raise ValueError('empty or truncated file')
        if head[:2] not in (b'II', b'MM'):
            raise ValueError('not a TIFF')
        o = '<' if head[:2] == b'II' else '>'
        f.seek(struct.unpack(o + 'I', head[4:])[0])
        (count,) = struct.unpack(o + 'H', f.read(2))
        tags = {}
        for _ in range(count):
            tag, kind, n, raw = struct.unpack(o + 'HHI4s', f.read(12))
            if n != 1:
                tags[tag] = None  # an array: not a layout this reader takes
            elif kind == 3:
                tags[tag] = struct.unpack(o + 'H', raw[:2])[0]
            elif kind == 4:
                tags[tag] = struct.unpack(o + 'I', raw)[0]
    try:
        h = TiffHeader(width=tags[256], height=tags[257],
                       bits=tags.get(258, 1), samples=tags.get(277, 1),
                       compression=tags.get(259, 1),
                       strip_offset=tags[273], strip_bytes=tags[279],
                       little_endian=(o == '<'),
                       orientation=tags.get(274))
    except KeyError as e:
        raise ValueError(f'no TIFF tag {e.args[0]}')
    if None in h[:-1]:
        raise ValueError('more than one strip, or array-valued layout tags')
    if (h.bits, h.samples) != (16, 1) or h.compression not in (0, 1):
        raise ValueError(f'{h.bits}-bit, {h.samples} samples, compression '
                         f'{h.compression}: not 16-bit uncompressed grey')
    if h.strip_bytes != h.width * h.height * 2:
        raise ValueError(f'strip is {h.strip_bytes} bytes, not '
                         f'{h.width}x{h.height}x2')
    # A partly copied file has a whole header and a short strip. Caught here,
    # with the other exclusions, rather than in the conversion, where one such
    # tile would stop every group still being staged.
    size = path.stat().st_size
    if size < h.strip_offset + h.strip_bytes:
        raise ValueError(f'truncated: {size} bytes, the strip ends at '
                         f'{h.strip_offset + h.strip_bytes}')
    return h


def read_tile(path: Path):
    """A tile's pixels as a ``uint16`` array, read from its one strip."""
    import numpy as np
    h = tiff_header(path)
    dtype = np.dtype('<u2' if h.little_endian else '>u2')
    with open(path, 'rb') as f:
        f.seek(h.strip_offset)
        data = f.read(h.strip_bytes)
    if len(data) != h.strip_bytes:
        raise ValueError(f'{path.name}: strip truncated')
    return np.frombuffer(data, dtype).reshape(h.height, h.width).astype(
        np.uint16)


def tile_pixels(tile: Tile):
    """A tile's pixels in the set's frame: :func:`read_tile`, turned back if
    the tile is one of :data:`UNROTATE`."""
    import numpy as np
    img = read_tile(tile.source)
    return np.ascontiguousarray(np.rot90(img, tile.turns)) if tile.turns \
        else img


def parse(path: Path) -> Optional[Tile]:
    m = TILE.match(path.name)
    if not m:
        return None
    return Tile(source=path,
                cornice=f'Cr{int(m["cornice"]):02d}',
                band=m['band'],
                filter=m['filter'],
                pass_=m['pass_'].lower(),
                x=int(m['x']), y=int(m['y']))


def is_ir(tile: Tile) -> bool:
    return tile.band.isdigit()


def collect(root: Path, size: Optional[Tuple[int, int]] = None
            ) -> Tuple[Dict[Tuple[str, str], List[Tile]], List[str],
                       List[str]]:
    """IR tiles under ``root``, grouped by (cornice, group); problems; and
    excluded tiles.

    A problem is anything that would make a run wrong rather than merely fail:
    an unparseable name, or two tiles of one group at one grid position (the
    second would silently overwrite the first's outputs).

    With ``size`` (width, height), each tile's header is read too, and a tile
    that is empty, unreadable, or not that size is excluded -- listed, and left
    out of its group -- unless :data:`UNROTATE` names it and turning it makes
    it that size, when it is kept with its ``turns`` set.
    """
    groups: Dict[Tuple[str, str], List[Tile]] = {}
    problems: List[str] = []
    excluded: List[str] = []
    skipped_rgb = 0
    for p in sorted(root.rglob('*')):
        if p.name.startswith('.') or p.suffix.lower() not in ('.tif', '.tiff'):
            continue
        tile = parse(p)
        if tile is None:
            problems.append(f'cannot parse {p.relative_to(root)}')
            continue
        if not is_ir(tile):
            skipped_rgb += 1
            continue
        if size is not None:
            try:
                h = tiff_header(p)
                turns = UNROTATE.get(
                    (tile.cornice, tile.group, tile.x, tile.y), 0)
                if turns % 2 and (h.height, h.width) == size:
                    tile = tile._replace(turns=turns)
                elif (h.width, h.height) != size:
                    raise ValueError(f'stored {h.width}x{h.height}, the set '
                                     f'is {size[0]}x{size[1]}')
                if h.orientation not in (None, 1):
                    raise ValueError(f'orientation tag {h.orientation}')
            except (OSError, ValueError, struct.error) as e:
                excluded.append(f'{tile.cornice} {tile.group} '
                                f'x{tile.x:02d}y{tile.y:02d}: {e} '
                                f'({p.relative_to(root)})')
                continue
        groups.setdefault((tile.cornice, tile.group), []).append(tile)

    for key, tiles in groups.items():
        seen: Dict[str, Tile] = {}
        for t in tiles:
            if t.stem in seen:
                problems.append(f'{key[0]} {key[1]}: x{t.x:02d}y{t.y:02d} twice: '
                                f'{seen[t.stem].source.name} and {t.source.name}')
            seen[t.stem] = t
        tiles.sort(key=lambda t: (t.y, t.x))
    if skipped_rgb:
        print(f'skipped {skipped_rgb} RGB tiles', file=sys.stderr)
    return groups, problems, excluded


def grid_summary(tiles: List[Tile]) -> str:
    xs = sorted({t.x for t in tiles})
    ys = sorted({t.y for t in tiles})
    full = len(xs) * len(ys)
    note = '' if full == len(tiles) else f', {full - len(tiles)} missing'
    return (f'x{xs[0]:02d}-{xs[-1]:02d} y{ys[0]:02d}-{ys[-1]:02d}'
            f' ({len(tiles)} tiles{note})')


def camera_file(width: int, height: int, focal: float) -> str:
    """A flat camera file (README, *Camera calibration file format*)."""
    return (f'fx {focal:g}\nfy {focal:g}\n'
            f'cx {width / 2:g}\ncy {height / 2:g}\n'
            f'width {width}\nheight {height}\n'
            f'k1 0\nk2 0\nk3 0\n')


# -- conversion (numpy) -------------------------------------------------------

def write_png(path: Path, img) -> None:
    """An 8-bit greyscale PNG of ``img`` (a 2-D ``uint8`` array).

    Written with ``zlib`` rather than an imaging library, which nothing else in
    the pipeline needs. Every row uses filter type 0 (none).
    """
    import struct as _s
    import zlib
    import numpy as np

    h, w = img.shape
    rows = np.zeros((h, w + 1), np.uint8)
    rows[:, 1:] = img

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (_s.pack('>I', len(data)) + kind + data
                + _s.pack('>I', zlib.crc32(kind + data) & 0xffffffff))

    path.write_bytes(
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', _s.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0))
        + chunk(b'IDAT', zlib.compress(rows.tobytes(), 3))
        + chunk(b'IEND', b''))

def stage_group(cornice: str, group: str, tiles: List[Tile], output: Path,
                force: bool = False, excluded: Optional[List[str]] = None
                ) -> str:
    """Write one group's 8-bit tiles and ``stage.json``. Returns a log line."""
    import numpy as np

    gdir = output / cornice / group
    images = gdir / 'images'
    record_path = gdir / 'stage.json'
    sources = {t.stem: str(t.source.resolve()) for t in tiles}
    mtimes = {t.stem: t.source.stat().st_mtime for t in tiles}
    unrotated = {t.stem: t.turns for t in tiles if t.turns}

    if not force and record_path.exists():
        old = json.loads(record_path.read_text())
        if (old.get('version') == STAGE_VERSION
                and old.get('sources') == sources
                and old.get('mtimes') == mtimes
                and old.get('unrotated', {}) == unrotated
                and all((images / f'{s}.png').exists() for s in sources)):
            return f'{cornice} {group}: current, skipping'

    lows, highs, shape = [], [], None
    for t in tiles:
        img = tile_pixels(t)
        if shape is None:
            shape = img.shape
        elif img.shape != shape:
            raise ValueError(f'{cornice} {group}: {t.source.name} is '
                             f'{img.shape}, the group is {shape}')
        sample = img[::SUBSAMPLE, ::SUBSAMPLE]
        lo, hi = np.percentile(sample, [LOW_PCT, HIGH_PCT])
        lows.append(float(lo))
        highs.append(float(hi))
    lo, hi = statistics.median(lows), statistics.median(highs)
    if hi - lo < 1:
        raise ValueError(f'{cornice} {group}: no dynamic range ({lo}..{hi})')

    images.mkdir(parents=True, exist_ok=True)
    # Clear tiles a previous staging wrote that are no longer in the group.
    for old in images.glob('*.png'):
        if old.stem not in sources:
            old.unlink()
    scale = 255.0 / (hi - lo)
    for t in tiles:
        img = tile_pixels(t).astype(np.float32)
        out = np.clip((img - lo) * scale + 0.5, 0, 255).astype(np.uint8)
        write_png(images / f'{t.stem}.png', out)

    record_path.write_text(json.dumps({
        'version': STAGE_VERSION,
        'cornice': cornice,
        'group': group,
        'band': tiles[0].band,
        'filter': tiles[0].filter,
        'pass': tiles[0].pass_,
        'size': [int(shape[1]), int(shape[0])],
        'stretch': {'low': lo, 'high': hi,
                    'percentiles': [LOW_PCT, HIGH_PCT]},
        'grid': grid_summary(tiles),
        'sources': sources,
        'mtimes': mtimes,
        # numpy.rot90's k applied to each turned-back tile (3: 90 deg clockwise)
        'unrotated': unrotated,
        'excluded': excluded or [],
    }, indent=1))
    note = f', {len(excluded)} excluded' if excluded else ''
    if unrotated:
        note += f', {len(unrotated)} turned back'
    return (f'{cornice} {group}: {len(tiles)} tiles{note}, '
            f'stretch {lo:.0f}..{hi:.0f}')


def mesh_files(mesh: Path) -> List[Path]:
    """The mesh, its ``.mtl``, and every file the ``.mtl`` names: what a link
    to it needs beside it to render textured. Raises ``ValueError`` if any is
    missing -- an untextured reference matches nothing."""
    mtl = mesh.with_suffix('.mtl')
    files = [mesh, mtl]
    if not mtl.is_file():
        raise ValueError(f'{mtl} not found')
    for line in mtl.read_text().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].lower().startswith('map_'):
            files.append(mesh.parent / parts[1].strip())
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise ValueError(f'missing beside {mesh.name}: {", ".join(missing)}')
    return files


def _relink(directory: Path, targets: List[Path]) -> None:
    """Make ``directory`` hold exactly a symlink to each of ``targets``.

    Only symlinks are ever removed, as the submitter's own staging does, so a
    real file someone put there is never touched -- and is refused.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for p in directory.iterdir():
        if p.is_symlink():
            p.unlink()
    for t in targets:
        link = directory / t.name
        if link.exists():
            raise ValueError(f'{link} exists and is not a link')
        link.symlink_to(t.resolve())


def build_registration_root(out: Path, groups, rows: Dict[str, List[str]]
                            ) -> Tuple[Path, List[str]]:
    """Lay ``out/registration_root/`` out for ``submit_registration_set_test``.

    One scroll per band group; under it, each cornice's staged tiles and its
    IR940 mesh. Returns the root and notes on cornices left without a mesh.
    """
    root = out / REGISTRATION_ROOT
    notes: List[str] = []
    meshes: Dict[str, List[Path]] = {}
    for c in sorted({c for c, _ in groups}):
        cell = rows.get(c, [c, '', ''])[2]
        if not cell:
            notes.append(f'{c}: no ir_reference_mesh in cornices.tsv; its '
                         f'groups will be skipped')
            continue
        try:
            meshes[c] = mesh_files(Path(cell))
        except ValueError as e:
            notes.append(f'{c}: {e}; its groups will be skipped')

    for (c, g) in sorted(groups):
        scroll = root / f'{SCROLL_PREFIX}{g}'
        tiles = sorted((out / c / g / 'images').glob('*.png'))
        # The submitter assigns a file to the cornice its path names, and
        # drops one naming two. Check with its own rule, on what it will read.
        for rel in [f'{c}/{t.name}' for t in tiles] + [
                f'{c}/{m.name}' for m in meshes.get(c, [])]:
            if cornice_tokens(rel) != {c}:
                raise ValueError(f'{rel}: submit_registration_set_test reads '
                                 f'it as {sorted(cornice_tokens(rel))}, not '
                                 f'{c}')
        _relink(scroll / IMAGES_SUBDIR / c, tiles)
        reg = scroll / MESHES_SUBDIR / c
        if c in meshes:
            _relink(reg, meshes[c])
        elif reg.is_dir():
            _relink(reg, [])  # a mesh that has since gone: unlink it
    return root, notes


def _stage_job(args):
    return stage_group(*args)


# -- main ---------------------------------------------------------------------

CORNICE_COLUMNS = ('cornice', 'recon_dir', 'ir_reference_mesh')

#: The tree ``submit_registration_set_test.py`` reads.
REGISTRATION_ROOT = 'registration_root'
#: Each band group is one "scroll" to that submitter: one job per cornice.
SCROLL_PREFIX = 'PHerc118-'


#: A packaged pgs-recon run of one cornice ("pezzo"): ``...Pz04_recon_<stamp>``.
RECON_DIR = re.compile(r'Pz(?P<n>\d+)_recon_(?P<stamp>\d{8}_\d{6})$')


def find_reconstructions(recon_root: Path
                         ) -> Tuple[Dict[str, Tuple[Path, Path]], List[str]]:
    """``{cornice: (recon_dir, IR940 mesh)}`` under ``recon_root``, and notes.

    A run with no ``*_IR940.obj`` is passed over with a note: it cannot be the
    reference. Of several usable runs of one cornice, the newest stamp wins.
    """
    found: Dict[str, Tuple[str, Path, Path]] = {}
    notes: List[str] = []
    for d in sorted(p for p in recon_root.iterdir() if p.is_dir()):
        m = RECON_DIR.search(d.name)
        if not m:
            continue
        cornice = f'Cr{int(m["n"]):02d}'
        mesh = d / f'{d.name}_IR940.obj'
        if not mesh.is_file():
            meshes = sorted(d.glob('*_IR940.obj'))
            if len(meshes) != 1:
                notes.append(f'{cornice}: {d.name} has '
                             f'{len(meshes) or "no"} *_IR940.obj; passed over')
                continue
            mesh = meshes[0]
        if cornice in found:
            older, newer = sorted([found[cornice], (m['stamp'], d, mesh)],
                                  key=lambda f: f[0])
            notes.append(f'{cornice}: {older[1].name} and {newer[1].name}; '
                         f'using the newer')
            found[cornice] = newer
        else:
            found[cornice] = (m['stamp'], d, mesh)
    return {c: (d.resolve(), mesh.resolve())
            for c, (_, d, mesh) in found.items()}, notes


def read_cornices(path: Path) -> Dict[str, List[str]]:
    """``cornices.tsv`` as ``{cornice: [cells]}``; empty if absent. Columns
    past ``CORNICE_COLUMNS`` (an older file's overhead columns) are dropped."""
    rows: Dict[str, List[str]] = {}
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        cells = (line.split('\t') + [''] * len(CORNICE_COLUMNS))[
            :len(CORNICE_COLUMNS)]
        if not cells[0] or cells[0] == 'cornice' or cells[0].startswith('#'):
            continue
        rows[cells[0]] = [c.strip() for c in cells]
    return rows


def merge_cornices(rows: Dict[str, List[str]], cornices,
                   found: Dict[str, Tuple[Path, Path]]
                   ) -> Tuple[Dict[str, List[str]], List[str]]:
    """``rows`` with a row for every cornice, and empty reconstruction cells
    filled from ``found``. A filled cell is kept, and a disagreement noted."""
    rows = {c: list(r) for c, r in rows.items()}
    notes = []
    for c in cornices:
        row = rows.setdefault(c, [c] + [''] * (len(CORNICE_COLUMNS) - 1))
        if c not in found:
            if not row[1]:
                notes.append(f'{c}: no reconstruction found')
            continue
        for i, value in ((1, found[c][0]), (2, found[c][1])):
            if not row[i]:
                row[i] = str(value)
            elif row[i] != str(value):
                notes.append(f'{c}: keeping {CORNICE_COLUMNS[i]} {row[i]} '
                             f'over {value}')
    return rows, notes


def write_cornices(path: Path, rows: Dict[str, List[str]]) -> None:
    path.write_text('\t'.join(CORNICE_COLUMNS) + '\n' + ''.join(
        '\t'.join(rows[c]) + '\n' for c in sorted(rows)))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Stage tiled MSI IR groups for pgs-localize-set.')
    parser.add_argument('--root', type=Path, required=True,
                        help='The "all IR and RGB images" directory.')
    parser.add_argument('--output', type=Path, required=True,
                        help='Where staged groups, start.cam, cornices.tsv and '
                             'registration_root/ go.')
    parser.add_argument('--recon-root', type=Path, default=None,
                        help='Folder of packaged pgs-recon runs '
                             '(..._PzNN_recon_<stamp>/), to fill '
                             'cornices.tsv from. Give it as the cluster sees '
                             'it: these paths are what the jobs read.')
    parser.add_argument('--check', action='store_true',
                        help='Parse, group and validate; write nothing.')
    parser.add_argument('--cornices', nargs='+', default=None,
                        metavar='CrNN', help='Only these cornices.')
    parser.add_argument('--focal', type=float, default=None,
                        help=f'Starting focal in pixels (default '
                             f'{FOCAL_WIDTHS} x image width).')
    parser.add_argument('--width', type=int, default=2032)
    parser.add_argument('--height', type=int, default=2048)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true',
                        help='Restage groups even if current.')
    args = parser.parse_args(argv)

    groups, problems, excluded = collect(args.root, (args.width, args.height))
    if args.cornices:
        # Read as submit_registration_set_test's --cornice reads them.
        wanted = {t for c in args.cornices for t in cornice_tokens(c)}
        if not wanted:
            sys.exit(f'--cornices {args.cornices}: not a cornice name; use '
                     f'e.g. Cr04 or "Cornice 4"')
        groups = {k: v for k, v in groups.items() if k[0] in wanted}
    if not groups:
        sys.exit(f'no IR tiles found under {args.root}')

    all_tiles = [t for tiles in groups.values() for t in tiles]

    if args.cornices:
        excluded = [e for e in excluded if e.split()[0] in wanted]
    for (cornice, group), tiles in sorted(groups.items()):
        print(f'{cornice}\t{group}\t{grid_summary(tiles)}')
    print(f'{len(groups)} groups, {len(all_tiles)} tiles, '
          f'{len({c for c, _ in groups})} cornices')
    if excluded:
        print(f'\nEXCLUDED {len(excluded)} tiles:', *excluded, sep='\n  ',
              file=sys.stderr)
    if problems:
        print('\nPROBLEMS:', *problems, sep='\n  ', file=sys.stderr)
        sys.exit(1)

    cornices = sorted({c for c, _ in groups})
    cornices_tsv = args.output / 'cornices.tsv'
    rows, notes = read_cornices(cornices_tsv), []
    if args.recon_root is not None:
        found, notes = find_reconstructions(args.recon_root)
        rows, merge_notes = merge_cornices(rows, cornices, found)
        notes += merge_notes
        print()
        for c in cornices:
            print(f'{c}\t{Path(rows[c][1]).name or "-"}')
    if notes:
        print('\nRECONSTRUCTIONS:', *notes, sep='\n  ', file=sys.stderr)
    if args.check:
        return

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    focal = args.focal or FOCAL_WIDTHS * args.width
    (out / 'start.cam').write_text(camera_file(args.width, args.height, focal))

    jobs = [(c, g, tiles, out, args.force,
             [e for e in excluded if e.startswith(f'{c} {g} ')])
            for (c, g), tiles in sorted(groups.items())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for line in pool.map(_stage_job, jobs):
            print(line, flush=True)

    for (c, g) in sorted(groups):
        size = json.loads((out / c / g / 'stage.json').read_text())['size']
        if size != [args.width, args.height]:
            sys.exit(f'{c} {g}: tiles are {size[0]}x{size[1]}, start.cam is '
                     f'{args.width}x{args.height}; pass --width/--height')

    if args.recon_root is None:
        rows, _ = merge_cornices(rows, cornices, {})
    write_cornices(cornices_tsv, rows)
    try:
        root, mesh_notes = build_registration_root(out, groups, rows)
    except ValueError as e:
        sys.exit(str(e))
    if mesh_notes:
        print('\nMESHES:', *mesh_notes, sep='\n  ', file=sys.stderr)
    print(f'\nwrote {cornices_tsv}\n'
          f'wrote {root} ({len(groups)} groups)\n\n'
          f'Queue them (look at --dry-run first):\n'
          f'  pipeline/submit_registration_set_test.py {root} \\\n'
          f'    --pgs-container <byu-registration pgs-recon.sif> \\\n'
          f'    --camera {(out / "start.cam").resolve()} \\\n'
          f'    --run-dir <beside, not inside, {root.name}> --dry-run \\\n'
          f'    -- --no-vignette-mask --skip-texture')


if __name__ == '__main__':
    main()
