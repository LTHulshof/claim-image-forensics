import numpy as np
import pytest
from PIL import Image

import measure_probe_tiles as mp
from stubs import probe_stub


@pytest.fixture
def folder(tmp_path):
    arr = np.full((700, 1008, 3), 20, dtype=np.uint8)
    arr[336:672, 672:1008] = 250            # bright tile: row 2, col 3 (the stub's highest logit)
    Image.fromarray(arr).save(tmp_path / "edited.png")
    mask = np.zeros((700, 1008), dtype=np.uint8)
    mask[400:420, 700:760] = 255             # inside the bright tile
    mask[690:700, 0:10] = 255                # in the bottom strip PROBE never analyses
    Image.fromarray(mask).save(tmp_path / "edited_mask.png")
    Image.fromarray(arr).save(tmp_path / "no_mask.png")
    return tmp_path


def test_edit_tile_found_with_rank_kind_and_edge_coverage(folder):
    found = mp.pairs(folder, folder)
    assert [(i.name, m.name) for i, m in found] == [("edited.png", "edited_mask.png")]
    row = mp.measure(probe_stub(), *found[0])
    assert row["tiles"] == 6 and row["edge_tiles"] == 3 and row["edit_tiles"] == 3
    assert row["edit_tile_best_rank"] == "1/9" and row["edit_tile_is_highest"] is True
    assert row["edit_tile_best_kind"] == "regular" and row["max_local_kind"] == "regular"
    assert row["edit_tile_max_prob"] == row["max_local_score"] == row["max_regular_score"]
    assert row["edit_px"] == 20 * 60 + 10 * 10
    assert row["edit_outside_upstream_px"] == 100 and row["edit_uncovered_px"] == 0
    assert row["time_all_s"] >= 0 and row["time_regular_s"] >= 0


def test_unmasked_images_are_measured_with_empty_edit_columns(folder):
    Image.open(folder / "edited.png").save(folder / "genuine.png")
    found = mp.pairs(folder, None, unmasked=True)
    assert [(i.name, m) for i, m in found] == [("edited.png", None), ("genuine.png", None)]
    row = mp.measure(probe_stub(), *found[1])
    assert row["edge_tiles"] == 3 and row["edit_px"] == "" and row["edit_tile_best_kind"] == ""
    assert sorted(row) == sorted(mp.COLUMNS)


def test_blind_strip_place_stays_inside_the_dropped_remainder():
    # 4386 x 3272: bottom remainder 248 > right 18 -> bottom strip
    x0, y0, x1, y1 = mp.blind_strip_place(4386, 3272, mp.STRIP)
    assert (x1 - x0, y1 - y0) == (200, 6) and y0 >= 9 * 336 and y1 <= 3272
    # 1918 x 1732: right remainder 238 > bottom 52 -> right strip, long side vertical
    x0, y0, x1, y1 = mp.blind_strip_place(1918, 1732, mp.BLOCK)
    assert (x1 - x0, y1 - y0) == (160, 160) and x0 >= 5 * 336 and x1 <= 1918
    assert mp.blind_strip_place(1008, 672, mp.STRIP) is None       # nothing dropped
    assert mp.blind_strip_place(1008, 700, mp.BLOCK) is None       # 28 px: block does not fit


def test_make_blind_strips_pastes_ai_pixels_only_inside_the_mask_box(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (1008, 1000), (10, 10, 10)).save(photos / "car.jpg")   # bottom remainder 328
    source = np.zeros((400, 400, 3), dtype=np.uint8)
    source[100:300, 50:350] = 200                                            # the "AI" region
    Image.fromarray(source).save(tmp_path / "ai.png")
    ai_mask = np.zeros((400, 400), dtype=np.uint8)
    ai_mask[100:300, 50:350] = 255
    Image.fromarray(ai_mask).save(tmp_path / "ai_mask.png")
    out = tmp_path / "out"
    written = mp.make_blind_strips(photos, tmp_path / "ai.png", tmp_path / "ai_mask.png", out)
    assert [p.name for p in written] == ["car_blind-strip.png", "car_blind-block.png"]
    for path in written:
        edited = np.asarray(Image.open(path))
        mask = np.asarray(Image.open(out / f"{path.stem}_mask.png")) > 0
        assert (edited[mask] == 200).all() and (edited[~mask] == 10).all()
        assert not mask[:672].any()                                          # never inside a regular tile
    with pytest.raises(ValueError, match="outside the repository"):
        mp.make_blind_strips(photos, tmp_path / "ai.png", tmp_path / "ai_mask.png", mp.REPO_ROOT / "x")


def test_mask_with_same_name_in_other_folder(tmp_path, folder):
    masks = tmp_path / "masks"
    masks.mkdir()
    Image.open(folder / "edited_mask.png").save(masks / "edited.png")
    assert [m for _, m in mp.pairs(folder, masks)] == [masks / "edited.png"]


def test_output_must_be_outside_repository(folder):
    with pytest.raises(ValueError, match="outside the repository"):
        mp.write([], mp.REPO_ROOT / "out.csv")
    mp.write([], folder / "out" / "m.csv")
    assert (folder / "out" / "m.csv").read_text().startswith("image,width")
