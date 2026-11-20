"""Tests for `stage_pherc118_msi_ir`: PHerc 118's tiled MSI capture, staged as
the tree `submit_registration_set_test.py` queues.

What can go wrong silently here is the handoff. A tile assigned to the wrong
group or cornice still registers -- against the wrong mesh, or in a shared-K
solve with another band -- and a tree the submitter does not recognise queues
nothing and says only "skipped". So beside the parsing and conversion, the
round trip is pinned: the staged tree is handed to the submitter's own
`discover()` and must come back as one job per (group, cornice).

Parsing and the tree are stdlib-only; converting needs numpy and is skipped
without it. The module imports the submitter, so the pipeline extra is needed.
"""
import json
import struct
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

try:
    import stage_pherc118_msi_ir as stage
    import submit_registration_set_test as submitter
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

IR = ('Bod05b+PHerc118c04a+x01y02+0850(40)e0750g18b-0500'
      '+d050818t110835+f8T180.tif')
LL = ('Bod05b+PHerc118c11b+x05y06+0900(LL)e1000g20b-1000'
      '+d050818t121914+f8T180.tif')
RGB = ('Bod05b+PHerc118c04a+x00y00+Red(Hoy)e0140g00b00500'
       '+d050818t093653+f8T180.tif')


def write_raw_tiff(path: Path, width: int, height: int, pixels: bytes,
                   compression: int = 0, orientation=None) -> None:
    """A one-strip 16-bit grey TIFF laid out like the MSI tiles, including
    their `Compression = 0`, which libtiff refuses to decode."""
    entries = [(256, 3, width), (257, 3, height), (258, 3, 16),
               (259, 3, compression), (262, 3, 1), (273, 4, 0),
               (277, 3, 1), (278, 3, height), (279, 4, width * height * 2)]
    if orientation is not None:
        entries.append((274, 3, orientation))
    entries.sort()
    offset = 8 + 2 + 12 * len(entries) + 4
    out = bytearray(b'II*\x00' + struct.pack('<I', 8))
    out += struct.pack('<H', len(entries))
    for tag, kind, value in entries:
        if tag == 273:
            value = offset
        packed = (struct.pack('<HH', value, 0) if kind == 3
                  else struct.pack('<I', value))
        out += struct.pack('<HHI', tag, kind, 1) + packed
    out += struct.pack('<I', 0) + pixels
    path.write_bytes(bytes(out))


def touch_tree(root: Path, files):
    for folder, name in files:
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(b'')


def make_mesh(d: Path, name='R_IR940') -> Path:
    d.mkdir(parents=True)
    (d / f'{name}.obj').write_text('')
    (d / f'{name}.mtl').write_text(f'newmtl m\nmap_Kd {name}_map_Kd.jpg\n')
    (d / f'{name}_map_Kd.jpg').write_text('')
    return d / f'{name}.obj'


def make_staged(out: Path, cornice: str, group: str, n: int):
    images = out / cornice / group / 'images'
    images.mkdir(parents=True)
    for i in range(n):
        (images / f'{cornice}_{group}_x0{i + 1}y01.png').write_text('')


# -- filenames -----------------------------------------------------------------

def test_ir_tile_parses():
    t = stage.parse(Path(IR))
    assert (t.cornice, t.band, t.filter, t.pass_, t.x, t.y) == (
        'Cr04', '0850', '40', 'a', 1, 2)
    assert t.group == '0850-40-a'
    assert t.stem == 'Cr04_0850-40-a_x01y02'
    assert stage.is_ir(t)


def test_long_pass_filter_and_cornice():
    t = stage.parse(Path(LL))
    assert t.group == '0900-LL-b'
    assert t.cornice == 'Cr11'


def test_rgb_is_not_ir():
    assert not stage.is_ir(stage.parse(Path(RGB)))


def test_unparseable_name():
    assert stage.parse(Path('notes.tif')) is None


@pytest.mark.parametrize('name', [IR, LL])
def test_stem_is_safe_and_names_its_own_cornice(name):
    # The stem becomes file names all through the run's outputs, and the
    # submitter assigns the file by the cornice token in it.
    t = stage.parse(Path(name))
    assert t.stem.replace('_', '').replace('-', '').isalnum()
    assert submitter.cornice_tokens(t.stem) == {t.cornice}


# -- grouping ------------------------------------------------------------------

def test_groups_by_filename_not_folder(tmp_path):
    # The c08 RGB folder is spelled Bod05v on disk; c01's LL folder Pherc.
    touch_tree(tmp_path, [
        ('c04-IR/Bod05b+Pherc118c04+0850(40)a', IR),
        ('c04-IR/Bod05b+Pherc118c04+0850(40)a', IR.replace('x01y02', 'x02y02')),
        ('c04-IR/other', IR.replace('c04a', 'c04b')),
        ('c04-RGB/Bod05v+PHerc118c04+Red(Hoy)a', RGB),
        ('c04-IR', '.DS_Store'),
    ])
    groups, problems, _ = stage.collect(tmp_path)
    assert problems == []
    assert sorted(groups) == [('Cr04', '0850-40-a'), ('Cr04', '0850-40-b')]
    assert [t.stem for t in groups[('Cr04', '0850-40-a')]] == [
        'Cr04_0850-40-a_x01y02', 'Cr04_0850-40-a_x02y02']


def test_passes_never_mix(tmp_path):
    touch_tree(tmp_path, [('a', IR), ('b', IR.replace('c04a', 'c04b'))])
    groups, _, _ = stage.collect(tmp_path)
    assert len(groups) == 2


def test_duplicate_grid_position_is_a_problem(tmp_path):
    touch_tree(tmp_path, [('one', IR),
                          ('two', IR.replace('t110835', 't999999'))])
    _, problems, _ = stage.collect(tmp_path)
    assert len(problems) == 1 and 'x01y02 twice' in problems[0]


def test_empty_rotated_and_reoriented_tiles_are_excluded(tmp_path):
    good, empty, rotated, tagged = (
        tmp_path / IR.replace('x01y02', f'x0{i}y02') for i in range(1, 5))
    write_raw_tiff(good, 4, 2, bytes(16), orientation=1)
    empty.write_bytes(b'')
    write_raw_tiff(rotated, 2, 4, bytes(16), compression=1)
    write_raw_tiff(tagged, 4, 2, bytes(16), orientation=3)
    groups, problems, excluded = stage.collect(tmp_path, (4, 2))
    assert problems == []
    assert [t.stem for t in groups[('Cr04', '0850-40-a')]] == [
        'Cr04_0850-40-a_x01y02']
    assert len(excluded) == 3
    assert 'x02y02: empty' in excluded[0]
    assert 'x03y02: stored 2x4' in excluded[1]
    assert 'x04y02: orientation tag 3' in excluded[2]


def test_listed_rotated_tile_is_kept_and_turned(tmp_path, monkeypatch):
    # Cr09's two Photoshop-rotated tiles are in UNROTATE by position.
    assert stage.UNROTATE[('Cr09', '0900-LL-b', 4, 4)] == 3
    monkeypatch.setattr(stage, 'UNROTATE', {('Cr04', '0850-40-a', 2, 2): 3,
                                            ('Cr04', '0850-40-a', 3, 2): 3})
    turned, fixed = (tmp_path / IR.replace('x01y02', f'x0{i}y02')
                     for i in (2, 3))
    write_raw_tiff(turned, 2, 4, bytes(16), compression=1)
    write_raw_tiff(fixed, 4, 2, bytes(16))  # a corrected copy: left alone
    groups, problems, excluded = stage.collect(tmp_path, (4, 2))
    assert problems == [] and excluded == []
    assert [(t.stem, t.turns) for t in groups[('Cr04', '0850-40-a')]] == [
        ('Cr04_0850-40-a_x02y02', 3), ('Cr04_0850-40-a_x03y02', 0)]


def test_partly_copied_tile_is_excluded_not_fatal(tmp_path):
    # Whole header, short strip: what an interrupted copy leaves. It must be
    # excluded with the others, before conversion starts.
    good = tmp_path / IR
    cut = tmp_path / IR.replace('x01y02', 'x02y02')
    write_raw_tiff(good, 4, 2, bytes(16))
    write_raw_tiff(cut, 4, 2, bytes(16))
    cut.write_bytes(cut.read_bytes()[:-5])
    groups, problems, excluded = stage.collect(tmp_path, (4, 2))
    assert problems == []
    assert [t.stem for t in groups[('Cr04', '0850-40-a')]] == [
        'Cr04_0850-40-a_x01y02']
    assert len(excluded) == 1 and 'x02y02: truncated' in excluded[0]


def test_grid_summary_counts_holes():
    tiles = [stage.parse(Path(IR.replace('x01y02', f'x0{x}y0{y}')))
             for x, y in [(1, 1), (2, 1), (1, 2)]]
    assert stage.grid_summary(tiles) == 'x01-02 y01-02 (3 tiles, 1 missing)'


# -- reconstructions and cornices.tsv ------------------------------------------

def _recon(root: Path, name: str, mesh: bool = True) -> Path:
    d = root / name
    d.mkdir()
    (d / 'metadata.json').write_text('{}')
    if mesh:
        (d / f'{name}_IR940.obj').write_text('')
    return d


def test_pz_is_the_cornice_and_newest_wins(tmp_path):
    _recon(tmp_path, 'PHerc118aPz04_recon_20260919_192026')
    new = _recon(tmp_path, 'PHerc118aPz04_recon_20261002_221036')
    _recon(tmp_path, 'PHerc118aPz10_recon_20261002_221036')
    _recon(tmp_path, 'PHerc118aPz05_recon_20260919_194029', mesh=False)
    (tmp_path / 'notes').mkdir()
    found, notes = stage.find_reconstructions(tmp_path)
    assert sorted(found) == ['Cr04', 'Cr10']
    assert found['Cr04'][0].name == new.name
    assert found['Cr04'][1].name == f'{new.name}_IR940.obj'
    assert len(notes) == 2
    assert any('Pz05' in n and 'no *_IR940.obj' in n for n in notes)


def test_filled_cells_survive_and_empty_ones_fill(tmp_path):
    path = tmp_path / 'cornices.tsv'
    # An older file's two overhead columns are read and dropped.
    path.write_text('cornice\trecon_dir\tir_reference_mesh\t'
                    'overhead_calibration\toverhead_image\n'
                    'Cr04\t/mine\t\t/oh.json\t/oh.png\n')
    found = {'Cr04': (Path('/pgs/r4'), Path('/pgs/r4/m.obj')),
             'Cr05': (Path('/pgs/r5'), Path('/pgs/r5/m.obj'))}
    rows, notes = stage.merge_cornices(stage.read_cornices(path),
                                       ['Cr04', 'Cr05', 'Cr06'], found)
    stage.write_cornices(path, rows)
    again = stage.read_cornices(path)
    assert again['Cr04'] == ['Cr04', '/mine', '/pgs/r4/m.obj']
    assert again['Cr05'] == ['Cr05', '/pgs/r5', '/pgs/r5/m.obj']
    assert again['Cr06'] == ['Cr06', '', '']
    assert any('keeping recon_dir /mine' in n for n in notes)
    assert any('Cr06: no reconstruction' in n for n in notes)


# -- the tree, and the submitter reading it ------------------------------------

def test_mesh_without_its_texture_is_refused(tmp_path):
    mesh = make_mesh(tmp_path / 'R')
    (mesh.parent / 'R_IR940_map_Kd.jpg').unlink()
    with pytest.raises(ValueError):
        stage.mesh_files(mesh)


def _stage_tree(tmp_path):
    out = tmp_path / 'out'
    mesh = make_mesh(tmp_path / 'pgs' / 'R')
    make_staged(out, 'Cr04', '0850-40-a', 2)
    make_staged(out, 'Cr04', '0850-40-b', 1)
    make_staged(out, 'Cr05', '0850-40-a', 1)
    groups = {('Cr04', '0850-40-a'): [], ('Cr04', '0850-40-b'): [],
              ('Cr05', '0850-40-a'): []}
    rows = {'Cr04': ['Cr04', '/r', str(mesh)], 'Cr05': ['Cr05', '', '']}
    return out, groups, rows


def test_one_scroll_per_group_with_tiles_and_mesh(tmp_path):
    out, groups, rows = _stage_tree(tmp_path)
    root, notes = stage.build_registration_root(out, groups, rows)

    scroll = root / 'PHerc118-0850-40-a'
    images = scroll / submitter.IMAGES_SUBDIR / 'Cr04'
    reg = scroll / submitter.MESHES_SUBDIR / 'Cr04'
    assert sorted(p.name for p in images.iterdir()) == [
        'Cr04_0850-40-a_x01y01.png', 'Cr04_0850-40-a_x02y01.png']
    assert sorted(p.name for p in reg.iterdir()) == [
        'R_IR940.mtl', 'R_IR940.obj', 'R_IR940_map_Kd.jpg']
    assert all(p.is_symlink() for p in reg.iterdir())
    # Cr05 has tiles but no mesh.
    assert not (scroll / submitter.MESHES_SUBDIR / 'Cr05').exists()
    assert len(notes) == 1

    # Re-running replaces the links and leaves the same tree.
    stage.build_registration_root(out, groups, rows)
    assert len(list(reg.iterdir())) == 3


def test_submitter_discovers_one_job_per_group_and_cornice(tmp_path):
    out, groups, rows = _stage_tree(tmp_path)
    root, _ = stage.build_registration_root(out, groups, rows)

    jobs, skipped, notes = submitter.discover(root)

    assert sorted(j['name'] for j in jobs) == [
        'PHerc118-0850-40-a_Cr04', 'PHerc118-0850-40-b_Cr04']
    by_name = {j['name']: j for j in jobs}
    assert len(by_name['PHerc118-0850-40-a_Cr04']['images']) == 2
    assert by_name['PHerc118-0850-40-a_Cr04']['mesh'].name == 'R_IR940.obj'
    # The meshless cornice is reported, not silently dropped.
    assert skipped == [('PHerc118-0850-40-a', 'Cr05',
                        f'no .obj in {submitter.MESHES_SUBDIR}/')]
    assert notes == []


# -- conversion ----------------------------------------------------------------

def test_reads_the_strip_libtiff_refuses(tmp_path):
    np = pytest.importorskip('numpy')
    img = np.arange(12, dtype='<u2').reshape(3, 4) * 1000
    path = tmp_path / IR
    write_raw_tiff(path, 4, 3, img.tobytes())
    assert (stage.read_tile(path) == img).all()


def _read_png(path: Path):
    """Decode the writer's own PNG: one IDAT, filter 0 on every row."""
    import zlib
    data = path.read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    w, h, depth, colour = struct.unpack('>IIBB', data[16:26])
    assert (depth, colour) == (8, 0)
    i, idat = 8, b''
    while i < len(data):
        n, kind = struct.unpack('>I4s', data[i:i + 8])
        if kind == b'IDAT':
            idat += data[i + 8:i + 8 + n]
        i += 12 + n
    raw = zlib.decompress(idat)
    rows = [raw[r * (w + 1):(r + 1) * (w + 1)] for r in range(h)]
    assert all(row[0] == 0 for row in rows)
    return [list(row[1:]) for row in rows]


def test_fixed_shift_keeps_the_full_range_and_resume(tmp_path):
    np = pytest.importorskip('numpy')
    src, out = tmp_path / 'src', tmp_path / 'out'
    src.mkdir()
    tiles = []
    # Mostly-background edge tiles beside one with dark papyrus: what raised a
    # percentile stretch's black point and crushed the dark tile's papyrus.
    for i, (level, background) in enumerate(((64 * 50, 8),
                                             (64 * 400, 60), (64 * 400, 60))):
        img = np.full((64, 48), level, np.uint16)
        img[:background] = 65472  # saturated background, the 10-bit white
        img[-1, -1] = 0
        name = IR.replace('x01y02', f'x0{i + 1}y01')
        write_raw_tiff(src / name, 48, 64, img.astype('<u2').tobytes())
        tiles.append(stage.parse(src / name))

    line = stage.stage_group('Cr04', '0850-40-a', tiles, out)
    assert '3 tiles' in line
    gdir = out / 'Cr04' / '0850-40-a'
    record = json.loads((gdir / 'stage.json').read_text())
    assert record['size'] == [48, 64]
    assert record['shift'] == 8
    a = _read_png(gdir / 'images' / 'Cr04_0850-40-a_x01y01.png')
    b = _read_png(gdir / 'images' / 'Cr04_0850-40-a_x02y01.png')
    assert (len(a), len(a[0])) == (64, 48)
    # v >> 8, whatever else is in the group: dark papyrus is not crushed.
    assert a[32][24] == (64 * 50) >> 8 == 12
    assert b[62][24] == (64 * 400) >> 8 == 100
    assert a[0][0] == b[0][0] == 255
    assert a[-1][-1] == 0

    assert 'current, skipping' in stage.stage_group(
        'Cr04', '0850-40-a', tiles, out)


def test_turned_tile_is_staged_in_the_set_frame(tmp_path, monkeypatch):
    np = pytest.importorskip('numpy')
    monkeypatch.setattr(stage, 'UNROTATE', {('Cr04', '0850-40-a', 2, 1): 3})
    src, out = tmp_path / 'src', tmp_path / 'out'
    src.mkdir()
    # A 48x32 (wide) scene; one tile stored as is, one turned 90 deg
    # counter-clockwise, as Photoshop left Cr09's.
    scene = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48) * 40
    for i, img in ((1, scene), (2, np.rot90(scene, 1))):
        name = IR.replace('x01y02', f'x0{i}y01')
        h, w = img.shape
        write_raw_tiff(src / name, w, h,
                       np.ascontiguousarray(img).astype('<u2').tobytes())
    groups, _, excluded = stage.collect(src, (48, 32))
    assert excluded == []
    tiles = groups[('Cr04', '0850-40-a')]
    assert 'turned back' in stage.stage_group('Cr04', '0850-40-a', tiles, out)
    images = out / 'Cr04' / '0850-40-a' / 'images'
    assert (_read_png(images / 'Cr04_0850-40-a_x02y01.png')
            == _read_png(images / 'Cr04_0850-40-a_x01y01.png'))
    record = json.loads((out / 'Cr04' / '0850-40-a' / 'stage.json').read_text())
    assert record['unrotated'] == {'Cr04_0850-40-a_x02y01': 3}
    assert record['size'] == [48, 32]
    assert 'current' in stage.stage_group('Cr04', '0850-40-a', tiles, out)


def test_png_is_readable_by_a_real_decoder(tmp_path):
    np = pytest.importorskip('numpy')
    Image = pytest.importorskip('PIL.Image')
    img = (np.arange(35, dtype=np.uint8).reshape(5, 7) * 7)
    stage.write_png(tmp_path / 'x.png', img)
    with Image.open(tmp_path / 'x.png') as im:
        assert im.mode == 'L'
        assert (np.asarray(im) == img).all()


def test_starting_camera_is_centred_and_undistorted():
    values = dict(line.split() for line in
                  stage.camera_file(2032, 2048, 5080).splitlines())
    assert values == {'fx': '5080', 'fy': '5080', 'cx': '1016', 'cy': '1024',
                      'width': '2032', 'height': '2048', 'k1': '0', 'k2': '0',
                      'k3': '0'}
