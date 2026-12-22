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


def test_edit_tile_found_with_rank_and_unanalysed_pixels(folder):
    found = mp.pairs(folder, folder)
    assert [(i.name, m.name) for i, m in found] == [("edited.png", "edited_mask.png")]
    row = mp.measure(probe_stub(), *found[0])
    assert row["tiles"] == 6 and row["edit_tiles"] == 1
    assert row["edit_tile_best_rank"] == 1 and row["edit_tile_is_highest"] is True
    assert row["edit_tile_max_prob"] == row["max_tile_score"]
    assert row["edit_px"] == 20 * 60 + 10 * 10 and row["edit_unanalysed_px"] == 100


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
