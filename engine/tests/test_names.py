"""Names: UCS categories for what the user types, library names from file names."""
import numpy as np
import pytest

from dekupaj import library, naming


def test_ucs_table_loads():
    rows = naming.ucs()
    assert len(rows) > 500 and all(r["Category"] and r["SubCategory"] and r["CatID"] for r in rows)
    assert naming.guess_category("zzz qqq") == "CUSTOM"
    assert naming.guess_category("heavy rain") == "RAIN" and naming.guess_category("footsteps") == "FOOTSTEPS" and naming.guess_category("Wind") == "WIND"


@pytest.mark.xfail(strict=True, reason="naming.py:300-305 returns the first UCS row whose Category OR SubCategory is a substring: "
                                       "'DOOR SLAM' -> AIRCRAFT (subcategory DOOR), 'CAR HORN' -> BOATS (HORN)")
@pytest.mark.parametrize("typed, category", [("DOORS", "DOORS"), ("DOOR SLAM", "DOORS"), ("CAR HORN", "VEHICLES"), ("GLASS BREAK", "GLASS"),
                                             ("GUN SHOT", "GUNS"), ("BIRD", "BIRDS"), ("WINDOW OPEN", "WINDOWS")])
def test_a_typed_name_lands_in_its_own_category(typed, category):
    assert naming.guess_category(typed) == category


def test_library_names_from_file_names():
    assert library.clean_name("DOORWood_Door Slam Heavy_ALT").upper().startswith("DOOR SLAM HEAVY")
    assert library.clean_name("door-slam_01").upper() == "DOOR SLAM"


@pytest.mark.xfail(strict=True, reason="library.py:74 takes any capitalised first word for a UCS CatID and drops it: 'DOOR_SLAM_01' -> 'SLAM'")
@pytest.mark.parametrize("stem, name", [("DOOR_SLAM_01", "DOOR SLAM"), ("RAIN_HEAVY", "RAIN HEAVY"), ("CAR_HORN_CLOSE", "CAR HORN CLOSE")])
def test_an_upper_case_file_name_keeps_its_first_word(stem, name):
    assert library.clean_name(stem).upper() == name


def test_library_remembers_a_name(tmp_path):
    lib = library.Library(tmp_path / "lib")
    e = np.zeros(512, np.float32)
    e[0] = 1
    assert lib.lookup(e) is None
    lib.add(e, "KAPI ÇARPMASI", "DOORS", "rename:x")
    assert lib.lookup(e)["name"] == "KAPI ÇARPMASI" and lib.lookup(np.roll(e, 1)) is None
    again = library.Library(tmp_path / "lib")
    assert len(again) == 1 and again.lookup(e)["category"] == "DOORS"
