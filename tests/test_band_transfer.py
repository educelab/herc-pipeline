"""Tests for texturing one PHerc 118 band group through another's registration.

The silent failure here is a tile textured through the wrong tile's camera, so
the pairing is pinned against the names staging actually writes. The alignment
check is tested on synthetic images with a known shift and scale.
"""
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

try:
    import band_transfer as bt
    import stage_pherc118_msi_ir as stage
    import submit_band_transfer_test as submitter
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


def make_reference(run: Path, stems, failed=(), masks=None):
    """A finished set-test run with a calibration for each of ``stems``."""
    views = run / 'viewset' / 'views'
    (run / 'images').mkdir(parents=True)
    status = {}
    for s in stems:
        (views / s).mkdir(parents=True)
        (views / s / f'{s}_calibration.json').write_text('{}')
        (run / 'images' / f'{s}.png').write_bytes(b'')
        status[s] = {'status': 'failed' if s in failed else 'done'}
    (run / 'viewset' / 'pgs-localize-set.json').write_text(
        json.dumps({'views': status}))
    if masks:
        vdir = run / 'viewset' / 'reference' / 'vignette'
        vdir.mkdir(parents=True)
        (vdir / 'group_000.png').write_bytes(b'')
        (vdir / 'groups.json').write_text(json.dumps(
            {'groups': [{'mask': 'group_000.png', 'members': masks}]}))
    (run / 'run_record.json').write_text(json.dumps(
        {'qa_worst': 'review', 'ir_reference_mesh': '/m.obj',
         'container': '/c.sif'}))
    return run


def test_tile_key_reads_the_stems_staging_writes():
    tile = stage.Tile(Path('x.tif'), 'Cr04', '0650', '40', 'b', 3, 12)
    key = bt.tile_key(tile.stem)
    assert key == bt.TileKey('Cr04', '0650-40-b', 3, 12)
    assert bt.tile_key('Cornice4_tile') is None


def test_pairs_by_grid_position_and_skips_unlocalized(tmp_path):
    ref = make_reference(
        tmp_path / 'ref',
        ['Cr04_0950-40-a_x01y01', 'Cr04_0950-40-a_x01y02'],
        failed=['Cr04_0950-40-a_x01y02'],
        masks=['Cr04_0950-40-a_x01y01'])
    images = [tmp_path / f'{s}.png' for s in (
        'Cr04_0650-40-a_x01y01', 'Cr04_0650-40-a_x01y02',
        'Cr04_0650-40-a_x02y01', 'not_a_tile')]
    pairs, unpaired = bt.pair_tiles(ref, images)

    assert [p['stem'] for p in pairs] == ['Cr04_0650-40-a_x01y01']
    p = pairs[0]
    view = ref / 'viewset' / 'views' / 'Cr04_0950-40-a_x01y01'
    assert p['calibration'] == str(view / 'Cr04_0950-40-a_x01y01_calibration.json')
    assert p['reference_image'] == str(ref / 'images' /
                                       'Cr04_0950-40-a_x01y01.png')
    assert p['mask'].endswith('vignette/group_000.png')
    assert len(unpaired) == 3


# -- alignment ----------------------------------------------------------------

np = pytest.importorskip('numpy')


def texture(n=256, shift=(0.0, 0.0), scale=1.0, seed=0):
    """1/f noise over the band the shift is measured in, sampled at
    ``scale`` about the centre and moved by ``shift`` (dx, dy). Analytic, so
    sub-pixel moves are exact."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    c = (n - 1) / 2
    u = (x - c - shift[0]) / scale
    v = (y - c - shift[1]) / scale
    img = np.zeros_like(u)
    for _ in range(400):
        fx, fy = rng.uniform(-0.1, 0.1, 2)
        img += np.cos(2 * np.pi * (fx * u + fy * v) + rng.uniform(0, 6.3)
                      ) / np.hypot(fx, fy)
    return (img / img.std()).astype(np.float32)


def test_identical_tiles_are_aligned():
    r = bt.measure_alignment(texture(), texture())
    assert r['shift_px'] < 0.05 and r['scale_edge_px'] < 0.05
    assert r['grade'] == 'ok'


def test_shift_is_measured_to_subpixel():
    r = bt.measure_alignment(texture(), texture(shift=(1.5, -0.7)))
    assert r['dx'] == pytest.approx(1.5, abs=0.1)
    assert r['dy'] == pytest.approx(-0.7, abs=0.1)
    assert r['grade'] == 'review'


def test_refocus_shows_as_scale_not_shift():
    r = bt.measure_alignment(texture(), texture(scale=1.01))
    assert r['shift_px'] < 0.2
    assert r['scale'] == pytest.approx(0.01, rel=0.25)
    assert r['grade'] in ('review', 'misaligned')


def test_a_fixed_pattern_shared_by_unrelated_tiles_is_not_alignment():
    # Every tile carries the sensor's high-frequency pattern; matching on it
    # would call any two tiles aligned.
    pattern = np.random.default_rng(9).normal(0, 1, (256, 256))
    pattern = (pattern - np.roll(pattern, 1, 1)).astype(np.float32)
    r = bt.measure_alignment(texture(seed=1) + pattern,
                             texture(seed=2) + pattern)
    assert r['grade'] != 'ok'


def test_a_restaged_tile_is_aligned_with_the_one_it_was_registered_from():
    # Restaging remaps a tile's values (a stretch to a shift, clipping at
    # both ends) and moves nothing: the alignment check must say so.
    a = texture()
    restaged = np.clip(a * 0.6 + 0.4, -1.0, 1.5)
    r = bt.measure_alignment(a, restaged)
    assert r['shift_px'] < 0.1 and r['grade'] == 'ok'


def test_align_reads_staged_pngs(tmp_path):
    def png(name, img):
        path = tmp_path / name
        stage.write_png(path, np.clip(img * 20 + 128, 0, 255).astype(np.uint8))
        return str(path)

    spec = {'views': [{'stem': 'b', 'reference_image': png('a.png', texture()),
                       'image': png('b.png', texture(shift=(3, 0)))}]}
    report = bt.align(spec)
    assert report['views']['b']['dx'] == pytest.approx(3, abs=0.2)
    assert report['worst'] == 'misaligned'


# -- submitter ----------------------------------------------------------------

def test_discover_queues_other_groups_of_the_same_pass(tmp_path):
    staged = tmp_path / 'staged'
    for c, g in (('Cr04', '0950-40-a'), ('Cr04', '0650-40-a'),
                 ('Cr04', '0650-40-b'), ('Cr09', '0650-40-a')):
        d = staged / c / g / 'images'
        d.mkdir(parents=True)
        (d / f'{c}_{g}_x01y01.png').write_bytes(b'')
    runs = tmp_path / 'runs'
    make_reference(runs / 'PHerc118-0950-40-a_Cr04', ['Cr04_0950-40-a_x01y01'])

    jobs, skipped = submitter.discover(staged, '0950-40-a', runs)

    assert [(j['cornice'], j['group'], j['n_pairs']) for j in jobs] == [
        ('Cr04', '0650-40-a', 1)]
    assert jobs[0]['name'] == 'PHerc118-0650-40-a_Cr04_via-0950-40-a'
    reasons = {(c, g): r for c, g, r in skipped}
    assert 'pass b' in reasons[('Cr04', '0650-40-b')]
    assert 'no finished reference' in reasons[('Cr09', '0650-40-a')]

    jobs, _ = submitter.discover(staged, '0950-40-a', runs, other_pass=True)
    assert {j['group'] for j in jobs} == {'0650-40-a', '0650-40-b'}


def test_reference_group_is_retextured_through_its_own_cameras(tmp_path):
    staged = tmp_path / 'staged'
    for g in ('0950-40-a', '0650-40-a'):
        d = staged / 'Cr04' / g / 'images'
        d.mkdir(parents=True)
        for xy in ('x01y01', 'x01y02'):  # x01y02: restaged, never localized
            (d / f'Cr04_{g}_{xy}.png').write_bytes(b'')
    runs = tmp_path / 'runs'
    make_reference(runs / 'PHerc118-0950-40-a_Cr04', ['Cr04_0950-40-a_x01y01'])

    jobs, _ = submitter.discover(staged, '0950-40-a', runs,
                                 groups={'0950-40-a'}, include_reference=True)
    assert [(j['group'], j['name'], j['n_pairs'], j['n_images'])
            for j in jobs] == [('0950-40-a', 'PHerc118-0950-40-a_Cr04_retexture',
                                1, 2)]
    pairs, unpaired = bt.pair_tiles(jobs[0]['reference'],
                                    sorted(jobs[0]['images'].glob('*.png')))
    assert [(p['stem'], p['reference_stem']) for p in pairs] == [
        ('Cr04_0950-40-a_x01y01', 'Cr04_0950-40-a_x01y01')]
    assert len(unpaired) == 1 and 'x01y02' in unpaired[0]

    # Not asked for, it is never queued; asked for, the others still are.
    jobs, _ = submitter.discover(staged, '0950-40-a', runs)
    assert [j['group'] for j in jobs] == ['0650-40-a']
    jobs, _ = submitter.discover(staged, '0950-40-a', runs,
                                 include_reference=True)
    assert {j['group'] for j in jobs} == {'0950-40-a', '0650-40-a'}
