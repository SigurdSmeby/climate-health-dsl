"""Tests for the from_csv generator (real-data-backed covariates)."""
import numpy as np
import pandas as pd
import pytest

from dsl.generators.from_csv import FromCsvGenerator
from tests.conftest import write_csv


@pytest.fixture
def csv_file(tmp_path):
    """A small single-location long-format CSV (24 monthly periods)."""
    periods = [f"{2010 + i // 12}-{i % 12 + 1:02d}" for i in range(24)]
    return write_csv(
        tmp_path / "real.csv", periods,
        rainfall=np.arange(24, dtype=float), mean_temperature=20.0,
    )


@pytest.fixture
def multi_location_csv(tmp_path):
    """A long-format CSV with two locations, 12 monthly periods each."""
    periods = [f"2010-{m + 1:02d}" for m in range(12)]
    return write_csv(
        tmp_path / "multi.csv", periods * 2,
        rainfall=list(range(12)) + list(range(100, 112)),
        location=["north"] * 12 + ["south"] * 12,
    )


def test_values_pass_through_unchanged(csv_file, rng):
    gen = FromCsvGenerator(file=str(csv_file), column="rainfall")
    series = gen.generate(10, "monthly", rng)
    assert np.array_equal(series, np.arange(10, dtype=float))


def test_output_length_is_n_periods(csv_file, rng):
    gen = FromCsvGenerator(file=str(csv_file), column="rainfall")
    assert len(gen.generate(7, "monthly", rng)) == 7


def test_too_few_rows_is_an_error_not_a_wrap(csv_file, rng):
    # The CSV has 24 periods; asking for 30 must refuse — never wrap or
    # extrapolate beyond the real data's dates.
    gen = FromCsvGenerator(file=str(csv_file), column="rainfall")
    with pytest.raises(ValueError, match="24"):
        gen.generate(30, "monthly", rng)


def test_missing_file_is_an_error(rng):
    with pytest.raises(ValueError, match="nope.csv"):
        FromCsvGenerator(file="nope.csv", column="rainfall")


def test_missing_column_lists_available(csv_file, rng):
    gen = FromCsvGenerator(file=str(csv_file), column="wind")
    with pytest.raises(ValueError) as excinfo:
        gen.generate(5, "monthly", rng)
    assert "wind" in str(excinfo.value)
    assert "rainfall" in str(excinfo.value)  # helpful: what IS there


def test_multi_location_requires_source_location(multi_location_csv, rng):
    gen = FromCsvGenerator(file=str(multi_location_csv), column="rainfall")
    with pytest.raises(ValueError) as excinfo:
        gen.generate(5, "monthly", rng)
    # The error must list the available source locations.
    assert "north" in str(excinfo.value) and "south" in str(excinfo.value)


def test_source_location_filters(multi_location_csv, rng):
    gen = FromCsvGenerator(
        file=str(multi_location_csv), column="rainfall", source_location="south"
    )
    series = gen.generate(5, "monthly", rng)
    assert np.array_equal(series, np.arange(100, 105, dtype=float))


def test_unknown_source_location_is_an_error(multi_location_csv, rng):
    gen = FromCsvGenerator(
        file=str(multi_location_csv), column="rainfall", source_location="east"
    )
    with pytest.raises(ValueError, match="east"):
        gen.generate(5, "monthly", rng)


def test_start_period_slices(csv_file, rng):
    gen = FromCsvGenerator(
        file=str(csv_file), column="rainfall", start_period="2010-07"
    )
    series = gen.generate(5, "monthly", rng)
    assert np.array_equal(series, np.arange(6, 11, dtype=float))


def test_unknown_start_period_is_an_error(csv_file, rng):
    gen = FromCsvGenerator(
        file=str(csv_file), column="rainfall", start_period="2030-01"
    )
    with pytest.raises(ValueError, match="2030-01"):
        gen.generate(5, "monthly", rng)


def test_period_resolution_mismatch_is_an_error(csv_file, rng):
    # Monthly source data cannot back a weekly scenario.
    gen = FromCsvGenerator(file=str(csv_file), column="rainfall")
    with pytest.raises(ValueError, match="weekly"):
        gen.generate(5, "weekly", rng)


def test_output_is_seed_independent(csv_file):
    # Real data involves no randomness: any seed gives the same series.
    gen = FromCsvGenerator(file=str(csv_file), column="rainfall")
    a = gen.generate(10, "monthly", np.random.default_rng(1))
    b = gen.generate(10, "monthly", np.random.default_rng(2))
    assert np.array_equal(a, b)


def test_works_with_bundled_laos_data(rng):
    # The shipped example: real data, 36 monthly periods per province.
    gen = FromCsvGenerator(
        file="examples/data/laos_subset.csv",
        column="rainfall",
        source_location="Bokeo",
    )
    series = gen.generate(36, "monthly", rng)
    assert len(series) == 36
    assert series[0] == pytest.approx(37.965)


def test_from_csv_unsorted_periods_are_sorted(tmp_path, rng):
    # Rows out of time order must be sorted by period before slicing,
    # so values map to the right periods (not file order).
    csv = write_csv(
        tmp_path / "unsorted.csv", ["2010-03", "2010-01", "2010-02", "2010-04"],
        rainfall=[30.0, 10.0, 20.0, 40.0],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall", start_period="2010-01")
    # Jan, Feb, Mar — must be 10, 20, 30 (not 10, 20, 40 in file order).
    assert list(gen.generate(3, "monthly", rng)) == [10.0, 20.0, 30.0]


def test_from_csv_unsorted_without_start_period(tmp_path, rng):
    csv = write_csv(
        tmp_path / "unsorted2.csv", ["2010-03", "2010-01", "2010-02"],
        rainfall=[3.0, 1.0, 2.0],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    assert list(gen.generate(3, "monthly", rng)) == [1.0, 2.0, 3.0]


def test_from_csv_duplicate_periods_rejected(tmp_path, rng):
    # A repeated period silently shifts alignment — reject it.
    csv = write_csv(
        tmp_path / "dup.csv", ["2010-01", "2010-01", "2010-02"],
        rainfall=[10.0, 999.0, 20.0],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    with pytest.raises(ValueError, match="duplicate"):
        gen.generate(2, "monthly", rng)


def test_from_csv_requires_time_period_for_start(tmp_path, rng):
    # No time_period column means start_period can't be honored.
    csv = tmp_path / "notp.csv"
    pd.DataFrame({"date": ["2010-01", "2010-02"], "rainfall": [1.0, 2.0]}).to_csv(
        csv, index=False
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall", start_period="2010-02")
    with pytest.raises(ValueError, match="time_period"):
        gen.generate(2, "monthly", rng)


def test_from_csv_empty_file(tmp_path, rng):
    # An empty file must give a clear from_csv error.
    csv = tmp_path / "empty.csv"
    csv.write_text("")
    with pytest.raises(ValueError, match="from_csv"):
        FromCsvGenerator(file=str(csv), column="rainfall").generate(2, "monthly", rng)


def test_from_csv_header_only(tmp_path, rng):
    # A header with no data rows must give a clear error, not IndexError.
    csv = tmp_path / "ho.csv"
    csv.write_text("time_period,rainfall\n")
    with pytest.raises(ValueError, match="no data"):
        FromCsvGenerator(file=str(csv), column="rainfall").generate(2, "monthly", rng)


def test_from_csv_non_numeric_clear_error(tmp_path, rng):
    # Text in the numeric column should give a clear from_csv message.
    csv = write_csv(
        tmp_path / "text.csv", ["2010-01", "2010-02", "2010-03"],
        rainfall=["1", "heavy", "3"],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    with pytest.raises(ValueError, match="rainfall"):
        gen.generate(3, "monthly", rng)


def test_from_csv_gap_in_periods_rejected(tmp_path, rng):
    # A missing period in the middle must be rejected, not silently
    # relabelled (Feb absent -> Mar's value written as Feb).
    csv = write_csv(
        tmp_path / "gaps.csv", ["2010-01", "2010-03", "2010-04"],
        rainfall=[10.0, 30.0, 40.0],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    with pytest.raises(ValueError, match="consecutive|gap"):
        gen.generate(3, "monthly", rng)


def test_from_csv_consecutive_periods_ok(tmp_path, rng):
    csv = write_csv(
        tmp_path / "ok.csv", ["2010-01", "2010-02", "2010-03"],
        rainfall=[1.0, 2.0, 3.0],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    assert list(gen.generate(3, "monthly", rng)) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("label", ["2010-00", "2010-13", "2010-99"])
def test_from_csv_impossible_monthly_label_rejected(tmp_path, rng, label):
    # Shape-valid but impossible calendar labels must be rejected.
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"time_period": [label, "2010-02"], "rainfall": [1.0, 2.0]}).to_csv(
        csv, index=False
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    with pytest.raises(ValueError):
        gen.generate(2, "monthly", rng)


def test_from_csv_infinite_value_rejected(tmp_path, rng):
    # Inf is numeric but not a valid covariate value.
    csv = write_csv(
        tmp_path / "inf.csv", ["2010-01", "2010-02", "2010-03"],
        rainfall=[1.0, float("inf"), 3.0],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    with pytest.raises(ValueError, match="finite|infinite|rainfall"):
        gen.generate(3, "monthly", rng)


def test_from_csv_daily_consecutive_ok(tmp_path, rng):
    # Daily data with no gaps passes (exercises the daily date-based check).
    csv = write_csv(
        tmp_path / "daily.csv", ["20100101", "20100102", "20100103"],
        rainfall=[1.0, 2.0, 3.0],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    assert list(gen.generate(3, "daily", rng)) == [1.0, 2.0, 3.0]


def test_from_csv_daily_gap_rejected(tmp_path, rng):
    # A missing day must be rejected (handles month/leap boundaries via dates).
    csv = write_csv(
        tmp_path / "dailygap.csv", ["20100101", "20100103"],
        rainfall=[1.0, 3.0],
    )
    gen = FromCsvGenerator(file=str(csv), column="rainfall")
    with pytest.raises(ValueError, match="gap|consecutive"):
        gen.generate(2, "daily", rng)


def test_a_csv_is_parsed_once_per_version(tmp_path, rng):
    """The engine builds a generator per (location, series), and collects
    planted features by building them all again, so one file was parsed
    dozens of times for a multi-location scenario."""
    import pandas as pd

    from dsl.generators import from_csv as module

    path = write_csv(
        tmp_path / "c.csv", [f"2000-{m:02d}" for m in range(1, 13)],
        rainfall=list(range(12)),
    )
    module._parse_csv.cache_clear()

    calls = []
    original = pd.read_csv

    def counting(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    module.pd.read_csv = counting
    try:
        gen = FromCsvGenerator(file=str(path), column="rainfall")
        for _ in range(5):
            gen.generate(12, "monthly", rng)
    finally:
        module.pd.read_csv = original

    assert len(calls) == 1, f"parsed {len(calls)} times, expected 1"


def test_an_edited_csv_is_re_read(tmp_path, rng):
    """The cache is keyed on mtime and size, not the path, or --watch
    would keep serving the file as it was when the session started."""
    import time

    import numpy as np

    path = write_csv(
        tmp_path / "c.csv", [f"2000-{m:02d}" for m in range(1, 13)],
        rainfall=[1.0] * 12,
    )
    gen = FromCsvGenerator(file=str(path), column="rainfall")
    assert np.allclose(gen.generate(3, "monthly", rng), 1.0)

    time.sleep(0.01)
    write_csv(path, [f"2000-{m:02d}" for m in range(1, 13)], rainfall=[9.0] * 12)
    assert np.allclose(gen.generate(3, "monthly", rng), 9.0)


def test_a_caller_cannot_corrupt_the_cached_frame(tmp_path):
    """Handing out the cached object itself would let one series' edits
    reach the next read."""
    from dsl.generators.from_csv import _read_csv_cached

    path = write_csv(
        tmp_path / "c.csv", [f"2000-{m:02d}" for m in range(1, 13)],
        rainfall=[1.0] * 12,
    )
    frame = _read_csv_cached(path)
    frame.loc[0, "rainfall"] = -999.0
    assert _read_csv_cached(path).loc[0, "rainfall"] == 1.0


def test_blank_location_cells_are_not_counted_as_locations(tmp_path):
    """NaN != NaN, so blank cells never deduplicate and each became its own
    "location" — enough to push a single-location file down the
    multi-location branch and fail with "not in the file"."""
    import pandas as pd

    from dsl.generators.from_csv import _locations_in_cached

    path = tmp_path / "gappy.csv"
    pd.DataFrame(
        [
            {
                "time_period": f"2000-{m:02d}",
                "location": "oslo" if m % 2 else None,
                "rainfall": 5.0,
            }
            for m in range(1, 13)
        ]
    ).to_csv(path, index=False)
    _locations_in_cached.cache_clear()

    assert FromCsvGenerator.locations_in(str(path)) == ["oslo"]


@pytest.fixture
def integer_location_csv(tmp_path):
    """A long-format CSV whose location ids are bare digits.

    pandas reads such a column as int64, which is what made a quoted "1"
    in a scenario fail to match.
    """
    periods = [f"2010-{m + 1:02d}" for m in range(12)]
    return write_csv(
        tmp_path / "ints.csv", periods * 2,
        rainfall=list(range(12)) + list(range(100, 112)),
        location=[1] * 12 + [2] * 12,
    )


def test_a_quoted_location_matches_an_integer_id(integer_location_csv, rng):
    # YAML cannot say whether 1 is text or a number, and the error used to
    # refuse '1' while listing it as available.
    gen = FromCsvGenerator(
        file=str(integer_location_csv), column="rainfall", source_location="1"
    )
    series = gen.generate(12, "monthly", rng)
    assert np.array_equal(series, np.arange(12, dtype=float))


def test_an_unquoted_location_still_matches_an_integer_id(
    integer_location_csv, rng
):
    gen = FromCsvGenerator(
        file=str(integer_location_csv), column="rainfall", source_location=2
    )
    series = gen.generate(12, "monthly", rng)
    assert np.array_equal(series, np.arange(100, 112, dtype=float))


def test_a_quoted_location_still_matches_a_text_id(multi_location_csv, rng):
    gen = FromCsvGenerator(
        file=str(multi_location_csv), column="rainfall", source_location="south"
    )
    series = gen.generate(12, "monthly", rng)
    assert np.array_equal(series, np.arange(100, 112, dtype=float))


def test_an_absent_location_lists_readable_ids(integer_location_csv, rng):
    # The old message printed "Available: [np.int64(1), np.int64(2)]".
    with pytest.raises(ValueError) as caught:
        FromCsvGenerator(
            file=str(integer_location_csv),
            column="rainfall",
            source_location="99",
        ).generate(12, "monthly", rng)
    message = str(caught.value)
    assert "np.int64" not in message
    assert "'1', '2'" in message


def test_the_several_locations_message_lists_readable_ids(
    integer_location_csv, rng
):
    with pytest.raises(ValueError) as caught:
        FromCsvGenerator(
            file=str(integer_location_csv), column="rainfall"
        ).generate(12, "monthly", rng)
    assert "np.int64" not in str(caught.value)


@pytest.mark.parametrize("label", ["2021-W53", "2020-W00", "2020-W99"])
def test_an_impossible_week_names_the_file_and_row(tmp_path, rng, label):
    # The shape check (^\d{4}-W\d{2}$) matches all of these. parse_period
    # holds the real rule and used to apply it later, from a place that no
    # longer knew which file or row the label came from.
    path = write_csv(
        tmp_path / "weeks.csv",
        ["2021-W01", "2021-W02", label],
        rainfall=[1.0, 2.0, 3.0],
    )
    with pytest.raises(ValueError) as caught:
        FromCsvGenerator(file=str(path), column="rainfall").generate(
            3, "weekly", rng
        )
    message = str(caught.value)
    assert "weeks.csv" in message
    assert "row 3" in message
    assert label in message


def test_an_impossible_month_is_rejected(tmp_path, rng):
    path = write_csv(
        tmp_path / "months.csv",
        ["2020-01", "2020-13"],
        rainfall=[1.0, 2.0],
    )
    with pytest.raises(ValueError, match="row 2"):
        FromCsvGenerator(file=str(path), column="rainfall").generate(
            2, "monthly", rng
        )


def test_a_valid_weekly_file_still_works(tmp_path, rng):
    path = write_csv(
        tmp_path / "ok.csv",
        ["2021-W01", "2021-W02", "2021-W03"],
        rainfall=[1.0, 2.0, 3.0],
    )
    series = FromCsvGenerator(file=str(path), column="rainfall").generate(
        3, "weekly", rng
    )
    assert np.array_equal(series, np.array([1.0, 2.0, 3.0]))


def test_location_codes_are_read_as_written(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("time_period,location,rain\n2020-01,0301,1\n2020-01,NA,2\n2020-01,,3\n")
    assert FromCsvGenerator.locations_in(str(path)) == ["0301", "NA"]
    for name, value in (("0301", 1), ("NA", 2)):
        generator = FromCsvGenerator(file=str(path), column="rain", source_location=name)
        assert generator.generate(1, "monthly", None).tolist() == [value]
