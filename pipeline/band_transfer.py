#!/usr/bin/env python3
"""TEST ONLY: texture one band group through another group's registration.

PHerc 118's MSI capture images every grid position in many bands. One band
group is registered with ``pgs-localize-set`` (the *reference*); every other
group reuses its per-tile cameras instead of being registered again. A tile is
paired with the reference tile at the same cornice and grid position, so
``Cr04_0650-40-a_x03y03`` is textured through
``views/Cr04_0950-40-a_x03y03/Cr04_0950-40-a_x03y03_calibration.json``.

That is only right if the camera did not move between the two exposures and
both bands focus alike. :func:`measure_alignment` checks it from the images:
phase correlation over the whole tile gives the shift, and over its four
quadrants gives the scale change a different focus would cause.

Pairing is stdlib-only, so the submitter and the job import this module on the
login node. ``align`` and ``combined`` need numpy (and ``combined`` pgs-recon),
so the job runs them *inside* the pgs-recon container:

    python band_transfer.py align SPEC OUT
    python band_transfer.py combined SPEC

where ``SPEC`` is the JSON :func:`write_spec` writes.
"""
import json
import re
import sys
import zlib
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

#: A staged tile's stem, as `stage_pherc118_msi_ir.Tile.stem` writes it.
STEM = re.compile(r'^(?P<cornice>Cr\d{2})_(?P<band>[^_-]+)-(?P<filter>[^_-]+)'
                  r'-(?P<pass_>[ab])_x(?P<x>\d+)y(?P<y>\d+)$')

#: Alignment grades, in pixels of the tile, for both the shift and the scale
#: spread. Provisional: set against the ~2 px floor the registration reaches.
ALIGN_OK_PX, ALIGN_REVIEW_PX = 0.5, 2.0
#: Below this phase-correlation peak (whole tile or any quadrant) the shift is
#: not trusted. Unrelated PHerc 118 tiles peak at 0.02 (quadrants up to 0.15).
MIN_PEAK = 0.1
#: Frequencies the shift is measured from, in cycles per pixel.
BAND = (0.005, 0.1)
#: Sub-pixel resolution of the shift: 1/UPSAMPLE px.
UPSAMPLE = 20


class TileKey(NamedTuple):
    cornice: str
    group: str  # '0950-40-a'
    x: int
    y: int

    @property
    def position(self) -> Tuple[str, int, int]:
        return self.cornice, self.x, self.y


def tile_key(stem: str) -> Optional[TileKey]:
    m = STEM.match(stem)
    if not m:
        return None
    return TileKey(m['cornice'], f'{m["band"]}-{m["filter"]}-{m["pass_"]}',
                   int(m['x']), int(m['y']))


# -- pairing (stdlib) ---------------------------------------------------------

def localized_views(viewset: Path) -> Dict[str, Path]:
    """``{stem: calibration}`` for every view the reference run localized.

    A view counts when its adjusted calibration exists and, if the run's
    manifest records the view, it is recorded as ``done``.
    """
    manifest = viewset / 'pgs-localize-set.json'
    statuses = {}
    if manifest.is_file():
        statuses = {s: v.get('status') for s, v in
                    json.loads(manifest.read_text()).get('views', {}).items()}
    out = {}
    for d in sorted((viewset / 'views').glob('*')):
        cal = d / f'{d.name}_calibration.json'
        if cal.is_file() and statuses.get(d.name, 'done') == 'done':
            out[d.name] = cal
    return out


def reference_masks(viewset: Path) -> Dict[str, Path]:
    """The reference run's vignette masks by stem, if it voted any. The lens is
    the same for every band, so its masks hold for the paired tiles too."""
    report = viewset / 'reference' / 'vignette' / 'groups.json'
    if not report.is_file():
        return {}
    groups = json.loads(report.read_text()).get('groups', [])
    return {s: report.parent / g['mask'] for g in groups for s in g['members']}


def pair_tiles(reference: Path, images: List[Path]
               ) -> Tuple[List[Dict], List[str]]:
    """Pair each image with the reference run's tile at its grid position.

    ``reference`` is a set-test run directory (``viewset/``, ``images/``).
    Returns the pairs and a note for each image left unpaired.
    """
    viewset = reference / 'viewset'
    views = localized_views(viewset)
    masks = reference_masks(viewset)
    by_position = {}
    for stem, cal in views.items():
        key = tile_key(stem)
        if key is not None:
            by_position[key.position] = (stem, cal)

    pairs, unpaired = [], []
    for image in sorted(images):
        key = tile_key(image.stem)
        if key is None:
            unpaired.append(f'{image.name}: not a staged tile name')
            continue
        if key.position not in by_position:
            unpaired.append(f'{image.name}: the reference has no localized '
                            f'tile at {key.cornice} x{key.x:02d}y{key.y:02d}')
            continue
        ref_stem, cal = by_position[key.position]
        ref_image = next(iter(sorted(
            (reference / 'images').glob(f'{ref_stem}.*'))), None)
        pairs.append({'stem': image.stem, 'image': str(image),
                      'reference_stem': ref_stem,
                      'reference_image': str(ref_image) if ref_image else None,
                      'calibration': str(cal),
                      'mask': str(masks[ref_stem]) if ref_stem in masks
                      else None})
    return pairs, unpaired


def write_spec(path: Path, pairs: List[Dict], **extra) -> Path:
    path.write_text(json.dumps({'views': pairs, **extra}, indent=1))
    return path


# -- alignment (numpy) --------------------------------------------------------

def read_gray(path: Path):
    """An 8- or 16-bit greyscale image as ``float32``. OpenCV when it is there
    (the container); otherwise the unfiltered 8-bit PNGs staging writes."""
    import numpy as np
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f'cannot read {path}')
        return img.astype(np.float32)
    data = Path(path).read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'{path}: not a PNG, and OpenCV is not installed')
    pos, idat, w = 8, b'', None
    while pos < len(data):
        n = int.from_bytes(data[pos:pos + 4], 'big')
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        if kind == b'IHDR':
            w, h = int.from_bytes(body[:4], 'big'), int.from_bytes(body[4:8],
                                                                   'big')
            if body[8:10] != b'\x08\x00':
                raise ValueError(f'{path}: not 8-bit grey')
        elif kind == b'IDAT':
            idat += body
        pos += 12 + n
    rows = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, w + 1)
    if rows[:, 0].any():
        raise ValueError(f'{path}: filtered PNG rows need OpenCV')
    return rows[:, 1:].astype(np.float32)


def phase_shift(a, b) -> Tuple[float, float, float]:
    """``(dx, dy, peak)`` such that ``b`` is ``a`` moved by (dx, dy) pixels.

    Phase correlation over ``BAND``, Hann-windowed, refined to 1/``UPSAMPLE`` px by an
    upsampled DFT around the peak (Guizar-Sicairos et al., 2008). ``peak`` is
    1 for identical images and falls as they stop resembling each other.
    """
    import numpy as np
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    # Only mid frequencies: above them the sensor's fixed pattern (and JPEG's
    # block grid) is common to every tile and pulls the peak to zero shift.
    f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    band = (f >= BAND[0]) & (f < BAND[1])
    cross = np.conj(fa) * fb
    cross = np.where(band, cross / (np.abs(cross) + 1e-12), 0)
    r = np.fft.ifft2(cross).real * (band.size / band.sum())
    peak = np.array(np.unravel_index(int(np.argmax(r)), r.shape), float)
    n = np.array(r.shape)
    peak[peak > n // 2] -= n[peak > n // 2]

    # The correlation on a fine grid 1.5 px across, centred on the peak.
    peak = np.round(peak * UPSAMPLE) / UPSAMPLE
    size = int(np.ceil(UPSAMPLE * 1.5))
    centre = size // 2
    fine = np.conj(cross)
    for length, offset in zip((w, h), (centre - peak[1] * UPSAMPLE,
                                       centre - peak[0] * UPSAMPLE)):
        kernel = np.exp(-2j * np.pi * (np.arange(size) - offset)[:, None]
                        * np.fft.fftfreq(length, UPSAMPLE))
        fine = np.tensordot(kernel, fine, axes=(1, -1))
    fine = np.abs(fine)
    best = np.array(np.unravel_index(int(np.argmax(fine)), fine.shape), float)
    dy, dx = peak + (best - centre) / UPSAMPLE
    return float(dx), float(dy), float(r.max())


def measure_alignment(reference, image) -> Dict:
    """How far ``image`` sits from ``reference``, the same grid position in
    the reference band.

    ``shift_px`` is the mean of the four quadrants' shifts, where a scale
    change cancels. Their differences from it are fitted to a scale change
    about the centre; ``scale_edge_px`` is what it amounts to at the tile's
    corners, which is how a refocus shows up. ``peak`` is the whole tile's.
    """
    import numpy as np
    a, b = reference, image
    if a.shape != b.shape:
        raise ValueError(f'sizes differ: {a.shape} and {b.shape}')
    h, w = a.shape
    peak = phase_shift(a, b)[2]
    quads, offsets = [], []
    for qy in (0, 1):
        for qx in (0, 1):
            sl = (slice(qy * h // 2, (qy + 1) * h // 2),
                  slice(qx * w // 2, (qx + 1) * w // 2))
            qdx, qdy, qpeak = phase_shift(a[sl], b[sl])
            quads.append({'dx': qdx, 'dy': qdy, 'peak': qpeak})
            # The quadrant's centre, relative to the tile's.
            offsets.append(((qx - 0.5) * w / 2, (qy - 0.5) * h / 2))
    dx = float(np.mean([q['dx'] for q in quads]))
    dy = float(np.mean([q['dy'] for q in quads]))
    num = sum((q['dx'] - dx) * ox + (q['dy'] - dy) * oy
              for q, (ox, oy) in zip(quads, offsets))
    den = sum(ox * ox + oy * oy for ox, oy in offsets)
    scale = num / den
    edge = abs(scale) * float(np.hypot(w, h)) / 2
    shift = float(np.hypot(dx, dy))
    worst = max(shift, edge)
    if peak < MIN_PEAK or min(q['peak'] for q in quads) < MIN_PEAK:
        grade = 'unreliable'
    elif worst <= ALIGN_OK_PX:
        grade = 'ok'
    elif worst <= ALIGN_REVIEW_PX:
        grade = 'review'
    else:
        grade = 'misaligned'
    return {'dx': dx, 'dy': dy, 'shift_px': shift, 'peak': peak,
            'scale': scale, 'scale_edge_px': edge, 'quadrants': quads,
            'grade': grade}


GRADE_ORDER = ('ok', 'review', 'unreliable', 'misaligned')


def align(spec: Dict) -> Dict:
    """Measure every pair in ``spec``; returns the report the job writes."""
    views = {}
    for v in spec['views']:
        if not v.get('reference_image'):
            views[v['stem']] = {'grade': 'unreliable',
                                'error': 'reference image not found'}
            continue
        try:
            views[v['stem']] = measure_alignment(
                read_gray(Path(v['reference_image'])),
                read_gray(Path(v['image'])))
        except ValueError as e:
            views[v['stem']] = {'grade': 'unreliable', 'error': str(e)}
        print(f'{v["stem"]}: {views[v["stem"]]["grade"]}', flush=True)
    grades = [r['grade'] for r in views.values()]
    return {'thresholds_px': {'ok': ALIGN_OK_PX, 'review': ALIGN_REVIEW_PX,
                              'min_peak': MIN_PEAK, 'provisional': True},
            'worst': max(grades, key=GRADE_ORDER.index) if grades else None,
            'counts': {g: grades.count(g) for g in GRADE_ORDER},
            'views': views}


# -- combined texture (pgs-recon) ---------------------------------------------

def combined(spec: Dict) -> Path:
    """One mesh textured from every paired tile, through the reference's
    calibrations: ``pgs-localize-set --combined-texture``'s steps, with the
    images swapped. ``TextureMesh`` chooses a view per face from the pixels,
    so seams may fall in different places than in the reference band."""
    import logging
    import cv2
    from pgs_recon import openmvg, openmvs
    from pgs_recon.utils.images import prepare_8bit_image
    from pgs_recon.utils.mesh_staging import ensure_ply_mesh
    from pgs_recon.viewset import combined as combined_mod
    from pgs_recon.viewset.field import undistort

    logging.basicConfig(level=logging.INFO)
    out = Path(spec['output'])
    views = spec['views']
    sources = out / 'sources'
    names = [prepare_8bit_image(Path(v['image']), sources).name for v in views]
    sfm = out / 'combined_sfm.json'
    sfm.write_text(json.dumps(combined_mod.merge_calibrations(
        [Path(v['calibration']) for v in views], names, sources.resolve()),
        indent=1))
    scene, undistorted = out / 'combined.mvs', out / 'undistorted'
    openmvg.mvg_to_mvs(sfm, scene=scene, images_dir=undistorted,
                       threads=spec.get('threads'))
    masked = [v for v in views if v.get('mask')]
    for v in masked:
        warped = undistort(Path(v['calibration']), Path(v['mask']))
        target = undistorted / f'{v["stem"]}.mask.png'
        if not cv2.imwrite(str(target), ((warped > 127) * 255).astype('uint8')):
            raise OSError(f'cannot write {target}')
    mesh = ensure_ply_mesh(Path(spec['mesh']), out, out_stem='combined')
    result = out / 'combined.obj'
    openmvs.mvs_texture(scene, mesh=mesh, output=result, export_type='obj',
                        resolution_level=0, global_seam_leveling=1,
                        local_seam_leveling=0,
                        ignore_mask_label=0 if masked else None,
                        max_threads=spec.get('threads'))
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] not in ('align', 'combined'):
        sys.exit('usage: band_transfer.py align SPEC OUT | combined SPEC')
    spec = json.loads(Path(argv[1]).read_text())
    if argv[0] == 'align':
        if len(argv) != 3:
            sys.exit('usage: band_transfer.py align SPEC OUT')
        Path(argv[2]).write_text(json.dumps(align(spec), indent=1))
    else:
        print(combined(spec))


if __name__ == '__main__':
    main()
