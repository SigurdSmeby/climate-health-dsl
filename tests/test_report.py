"""The results page: the right numbers go in, and nothing in them can break it."""
import json
import re

import pytest
import yaml

from dsl.cli.chap import collect, summarise
from dsl.cli.main import main
from dsl.cli.report import write_results_page


def _data(page):
    text = page.read_text()
    return json.loads(re.search(r'id="data">(.*?)</script>', text, re.DOTALL).group(1))


@pytest.fixture
def sweep(tmp_path):
    """Two settings, two locations, two models; one forecasts only 2 periods."""
    scenario = tmp_path / "s.yaml"
    scenario.write_text(yaml.safe_dump({
        "period": "monthly", "n_total": 30, "start_period": "2010-01", "seed": 1,
        "locations": {"a": {"population": 1000}, "</script><b>": {"population": 5000}},
        "events": {"storm": {"at": [20]}},
        "series": [
            {"name": "rain", "generate": "flat", "params": {"level": 0},
             "events": {"storm": {"add": 100}}},
            {"name": "cases", "counts": {"median_rate": 0.01, "max_rate": 0.3},
             "depends_on": [{"series": "rain", "lag": 2,
                             "effect": {"ratio": {"sweep": [1.0, 3.0]}, "per": 100}}]}],
        "probes": {"p": {"event": "storm", "at": 20, "horizon": 4}}}))
    out = tmp_path / "out"
    assert main(["run", str(scenario), "-o", str(out)]) == 0
    for probe in out.glob("*/probes/p"):
        (probe / "results").mkdir()
        for model, n in (("full", 4), ("short", 2)):
            answer = {w: {loc: [10.0, v, 10.0, 10.0][:n] for loc in ("a", "</script><b>")}
                      for w, v in (("A", 20.0), ("B", 10.0))}
            (probe / f"results/{model}.json").write_text(json.dumps(answer))
    return out


def _page(folder, **options):
    long = collect(folder, {})
    return write_results_page(folder, long, summarise(long, **options))


def test_the_page_holds_every_answer_and_what_the_model_saw(sweep):
    data = _data(_page(sweep))
    assert data["settings"] == ["ratio"] and len(data["answers"]) == 8
    planted = next(a for a in data["answers"] if a["setting"] == [3.0] and a["model"] == "full")
    assert (planted["at"], planted["reported"], planted["truth"]) == (2, 2.0, pytest.approx(3, abs=.01))
    control = next(a for a in data["answers"] if a["setting"] == [1.0])
    assert control["capture"] is None and control["reported"] == 2.0
    world = data["worlds"][f"{planted['dataset']}|p|{planted['location']}"]
    assert data["periods"][world["periods"]][world["at"]] == "2011-09"
    assert world["columns"]["rain"][world["at"]] == pytest.approx(100, abs=5)
    # One list per setting, not per answer: a control has no lag to warm up.
    assert len(data["periods"]) == 2


def test_a_name_cannot_end_the_script_block(sweep):
    text = _page(sweep).read_text()
    assert "</script><b>" not in text and "__DATA__" not in text
    assert text.count("</script>") == 2


def test_dsl_run_may_replace_a_folder_that_holds_a_page(sweep):
    page = _page(sweep)
    for results in sweep.glob("*/probes/p/results"):
        for answer in results.iterdir():
            answer.unlink()
    assert main(["run", str(sweep.parent / "s.yaml"), "-o", str(sweep)]) == 0
    assert not page.exists()
