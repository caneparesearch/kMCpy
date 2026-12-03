"""RuleBarrierModel rules: parsing, matching, symmetry-invariant exact rules, files from before 0.5."""

import re
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import kmcpy
from kmcpy.event import HopEvent
from kmcpy.models import BarrierRule, RuleBarrierModel
from kmcpy.structure import Occupation
from kmcpy.structure.state import SimulationState
from tests.helpers import make_state

FILES = Path(__file__).parent / "files"

RULES = [
    {"type": "constant", "barrier": 999},
    {"species": "Li", "min_count": 2, "barrier": 290},
    {"name": "mixed", "species": ["Li", 2], "sites": "all", "count": 3, "properties": {"barrier": 295, "prefactor": 2}},
]

EXPECTED_RULE_PAYLOADS = [
    {"name": "rule_0", "type": "constant", "properties": {"barrier": 999.0}},
    {"name": "rule_1", "type": "count", "properties": {"barrier": 290.0}, "species": "Li", "sites": "local", "min_count": 2},
    {"name": "mixed", "type": "count", "properties": {"barrier": 295.0, "prefactor": 2.0},
     "species": ["Li", 2], "sites": "all", "count": 3},
]


@pytest.mark.unit
def test_rule_payloads_are_normalized_and_round_trip():
    model = RuleBarrierModel(rules=RULES, default_barrier=300)
    payload = model.as_dict()

    assert payload["rules"] == EXPECTED_RULE_PAYLOADS
    assert payload["default_properties"] == {"barrier": 300.0}
    assert RuleBarrierModel.from_dict(payload).as_dict() == payload


# Sites 0..3 allow Li, Na, X (state 0, 1, 2) on a line lattice.
COUNT_RULES = {
    "li_local": {"species": "Li", "min_count": 2, "barrier": 1},
    "vacancy_mobile": {"species": "X", "sites": "mobile", "count": 1, "barrier": 1},
    "mixed_all": {"species": ["Li", "Na"], "sites": "all", "max_count": 2, "barrier": 1},
    "index_local": {"species": 1, "count": 0, "barrier": 1},
}
COUNT_EVENTS = {
    "e01": HopEvent(mobile_site_indices=(0, 1), local_site_indices=(1, 2, 3)),
    "e32": HopEvent(mobile_site_indices=(3, 2), local_site_indices=(0, 1)),
}
# Number of the 81 three-state occupations of 4 sites that each rule matches.
EXPECTED_MATCH_COUNTS = {
    ("li_local", "e01"): 21, ("li_local", "e32"): 9,
    ("vacancy_mobile", "e01"): 36, ("vacancy_mobile", "e32"): 36,
    ("mixed_all", "e01"): 33, ("mixed_all", "e32"): 33,
    ("index_local", "e01"): 24, ("index_local", "e32"): 36,
}


@pytest.mark.unit
@pytest.mark.parametrize("rule_name,event_name", sorted(EXPECTED_MATCH_COUNTS))
def test_count_rule_match_counts(rule_name, event_name):
    model = RuleBarrierModel(rules=[COUNT_RULES[rule_name]], default_barrier=-1)
    event = COUNT_EVENTS[event_name]
    states = [make_state([*occupation, 2]) for occupation in product(range(3), repeat=4)]
    matches = sum(model.rule_value(state=state, event=event) != -1 for state in states)
    assert matches == EXPECTED_MATCH_COUNTS[(rule_name, event_name)]


@pytest.mark.unit
def test_count_rules_count_what_their_description_says():
    """Brute-force reference for the match counts above."""
    event = COUNT_EVENTS["e01"]
    species = ("Li", "Na", "X")
    for occupation in product(range(3), repeat=4):
        state = make_state([*occupation, 2])
        local = [species[occupation[site]] for site in event.local_site_indices]
        model = RuleBarrierModel(rules=[COUNT_RULES["li_local"]], default_barrier=-1)
        assert (model.rule_value(state=state, event=event) == 1) == (local.count("Li") >= 2)


INVALID_RULES = [
    ("not a dict", TypeError, "Each barrier rule must be a dictionary"),
    ({"type": "bogus", "barrier": 1}, ValueError,
     "Unsupported barrier rule type 'bogus'. Supported types: ['constant', 'count', 'exact']"),
    ({"barrier": True}, TypeError, "'barrier' must be numeric"),
    ({"properties": {}}, ValueError, "'properties' must be a non-empty object"),
    ({"properties": {"barrier": "x"}}, TypeError, "Property 'barrier' must be a numeric value"),
    ({"species": "Na", "barrier": 1}, ValueError, "Count rules need 'count', 'min_count' or 'max_count'"),
    ({"species": "Na", "count": 1, "min_count": 0, "barrier": 1}, ValueError,
     "'count' cannot be combined with min_count or max_count"),
    ({"species": "Na", "count": -1, "barrier": 1}, ValueError, "'count' must be non-negative"),
    ({"species": "Na", "count": 1.0, "barrier": 1}, TypeError, "'count' must be an integer"),
    ({"species": [], "count": 1, "barrier": 1}, ValueError,
     "'species' must be a species name, a species index or a non-empty list of them"),
    ({"species": [-1], "count": 1, "barrier": 1}, ValueError,
     "'species' entries must be species names or nonnegative species indices"),
    ({"species": "Na", "sites": "canonical", "count": 1, "barrier": 1}, ValueError,
     "Unsupported sites selector 'canonical'. Supported selectors: ['local', 'mobile', 'all']"),
    ({"type": "exact", "environment": [], "barrier": 1}, ValueError, "Exact rules need a non-empty 'environment' list"),
    ({"type": "exact", "barrier": 1, "environment": [
        {"coords": [0, 0, 0], "allowed_species": ["Na", "X"], "role": "mobile", "species": "K"},
    ]}, ValueError, "Environment site species 'K' is not one of its allowed species ['Na', 'X']"),
    ({"type": "exact", "barrier": 1, "environment": [
        {"coords": [0, 0, 0], "allowed_species": ["Na", "X"], "role": "mobile", "species": "Na"},
    ]}, ValueError, "An exact rule's environment must have two 'mobile' sites (the hop ends)"),
]


@pytest.mark.unit
@pytest.mark.parametrize("rule,error,message", INVALID_RULES)
def test_invalid_rules_are_rejected(rule, error, message):
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        RuleBarrierModel(rules=[rule])


@pytest.mark.unit
def test_add_count_rule_returns_names_and_builds_equivalent_rules():
    model = RuleBarrierModel(default_barrier=300.0)
    names = [
        model.add_count_rule("X", barrier=270.0, sites="mobile", min_count=1, max_count=2),
        model.add_count_rule(["Li", "Na"], properties={"barrier": 295.0}, name="mixed", count=3),
    ]
    assert names == ["rule_0", "mixed"]
    assert model.as_dict()["rules"] == [
        {"name": "rule_0", "type": "count", "properties": {"barrier": 270.0},
         "species": "X", "sites": "mobile", "min_count": 1, "max_count": 2},
        {"name": "mixed", "type": "count", "properties": {"barrier": 295.0},
         "species": ["Li", "Na"], "sites": "local", "count": 3},
    ]

    rule = BarrierRule.from_dict({"species": "Li", "min_count": 1, "barrier": 270}, default_name="crowded")
    assert rule == BarrierRule(name="crowded", type="count", properties={"barrier": 270.0},
                               species=("Li",), sites="local", min_count=1)
    assert BarrierRule.from_dict(rule.as_dict()) == rule


@pytest.mark.unit
def test_count_rules_from_before_0_5_are_converted():
    model = RuleBarrierModel.from_dict({
        "@module": "kmcpy.models.local_barrier_model", "@class": "LocalBarrierModel",
        "default_properties": {"barrier": 300.0},
        "site_species": {"1": {"0": "P", "1": "Si"}},
        "rules": [
            {"type": "state_count", "state": "vacant", "sites": "local_env", "min_count": 1, "barrier": 250.0},
            {"occupation": 2, "sites": "mobile_ion", "count": 1, "barrier": 260.0},
            {"type": "species_count", "species": "Si", "max_count": 0, "barrier": 270.0},
        ],
    })
    assert [rule.as_dict() for rule in model.rules] == [
        {"name": "rule_0", "type": "count", "properties": {"barrier": 250.0}, "species": 1, "sites": "local", "min_count": 1},
        {"name": "rule_1", "type": "count", "properties": {"barrier": 260.0}, "species": 2, "sites": "mobile", "count": 1},
        {"name": "rule_2", "type": "count", "properties": {"barrier": 270.0}, "species": "Si", "sites": "local", "max_count": 0},
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "rule,message",
    [
        ({"pattern": ["*", 1], "barrier": 1}, "pattern rules were removed in 0.5"),
        ({"type": "pattern", "pattern": [0], "barrier": 1}, "pattern rules were removed in 0.5"),
        ({"type": "exact", "mobile_ion_indices": [0, 1], "local_env_indices": [2], "occupations": [0, 1, 1], "barrier": 1},
         "rules keyed by absolute site indices"),
        ({"barrier": 1, "mobile_site_indices": [0, 1], "local_site_indices": [2]}, "rules keyed by absolute site indices"),
        ({"state": 0, "sites": "canonical", "count": 1, "barrier": 1}, "the sites selector 'canonical'"),
        ({"state": 0, "sites": [2, 3], "count": 1, "barrier": 1}, "the sites selector [2, 3]"),
    ],
)
def test_rules_from_before_0_5_that_depend_on_site_order_raise(rule, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        BarrierRule.from_dict(rule)


# --- exact rules -------------------------------------------------------------


@pytest.fixture(scope="module")
def nasicon():
    """NASICON 2x2x2 with 15 % Na vacancies (seed 1) and its Na1-Na2 hops: the setup of the fixture file."""
    lattice = kmcpy.LatticeStructure.from_cif(
        FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
        {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True,
    )
    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    state = SimulationState(Occupation.random(supercell, {"Na": 0.85}, seed=1))
    events = kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")).generate(supercell)
    rotations = [
        op.rotation_matrix
        for op in SpacegroupAnalyzer(lattice.template_structure).get_point_group_operations(cartesian=True)
    ]
    return supercell, state, events.events, rotations


def _environment(entry):
    """Positions (relative to the hop midpoint), site kinds and species of an exact entry."""
    sites = entry["environment"]
    coords = np.array([site["coords"] for site in sites], dtype=float)
    mobile = [index for index, site in enumerate(sites) if site["role"] == "mobile"]
    coords -= coords[mobile].mean(axis=0)
    labels = [(tuple(site["allowed_species"]), site["role"], site["species"]) for site in sites]
    return coords, labels


def _related_by_rotation(first, second, rotations):
    """Independent check: a crystal point-group rotation about the hop midpoint maps one environment onto the other."""
    (coords_a, labels_a), (coords_b, labels_b) = first, second
    if len(coords_a) != len(coords_b):
        return False
    for rotation in rotations:
        distances = np.linalg.norm((coords_a @ rotation.T)[:, None] - coords_b[None], axis=-1)
        image = distances.argmin(axis=1)
        if (
            np.all(distances[np.arange(len(image)), image] < 1e-2)
            and len(set(image)) == len(image)
            and all(labels_a[i] == labels_b[j] for i, j in enumerate(image))
        ):
            return True
    return False


@pytest.mark.unit
def test_an_exact_rule_matches_exactly_the_symmetry_equivalent_environments(nasicon):
    _, state, events, rotations = nasicon
    entries = [RuleBarrierModel.entry_from_event_state(event, state, {"barrier": 1.0}) for event in events]
    environments = [_environment(entry) for entry in entries]
    total = 0
    for index in range(0, len(events), 3):
        model = RuleBarrierModel.from_exact_entries([entries[index]], default_barrier=0.0)
        matched = [model.rule_value(event=event, state=state) == 1.0 for event in events]
        expected = [_related_by_rotation(environments[index], other, rotations) for other in environments]
        assert matched == expected
        total += sum(matched)
    assert total > 2 * len(range(0, len(events), 3))  # most entries cover several events


@pytest.mark.unit
def test_an_exact_rule_does_not_depend_on_how_its_environment_is_written(nasicon):
    _, state, events, _ = nasicon
    entry = RuleBarrierModel.entry_from_event_state(events[4], state, {"barrier": 1.0})
    reference = RuleBarrierModel.from_exact_entries([entry], default_barrier=0.0)
    expected = [reference.rule_value(event=event, state=state) for event in events]
    rng = np.random.default_rng(0)
    for angle in (0.0, 0.7, 2.1):
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        order = rng.permutation(len(entry["environment"]))
        environment = [
            dict(entry["environment"][index], coords=list(rotation @ entry["environment"][index]["coords"] + 2.5))
            for index in order
        ]
        model = RuleBarrierModel.from_exact_entries([dict(entry, environment=environment)], default_barrier=0.0)
        assert [model.rule_value(event=event, state=state) for event in events] == expected


@pytest.mark.unit
def test_equivalent_exact_entries_are_rejected(nasicon):
    _, state, events, _ = nasicon
    entries = [RuleBarrierModel.entry_from_event_state(event, state, {"barrier": 1.0}) for event in events]
    pairs = (
        (first, second)
        for first in range(len(events))
        for second in range(first + 1, len(events))
        if RuleBarrierModel.from_exact_entries([entries[first]], default_barrier=0.0).rule_value(
            event=events[second], state=state
        ) == 1.0
    )
    first, second = next(pairs)
    with pytest.raises(ValueError, match=re.escape("has the same environment as 'exact_0' (up to symmetry)")):
        RuleBarrierModel.from_exact_entries([entries[first], entries[second]])


@pytest.mark.unit
def test_exact_rule_fixture_file_gives_the_tabulated_barriers(nasicon):
    """``files/input/rule_barrier_exact.json``: entries from the first 8 hops of the ``nasicon`` setup.

    Entry ``event_<i>`` (barrier 300 + 10 k) was made from event ``i``; events
    with none of these environments get the default 500 meV.
    """
    _, state, events, rotations = nasicon
    model = RuleBarrierModel.from_file(FILES / "input" / "rule_barrier_exact.json")
    assert [rule.name for rule in model.rules] == [f"event_{index}" for index in range(8)]
    model.initialize_state(state=state, event_library=None)
    barriers = [model.rule_value(event=event, state=state) for event in events]
    assert barriers[:8] == [300.0 + 10 * index for index in range(8)]

    tabulated = [_environment(rule_payload) for rule_payload in model.as_dict()["rules"]]
    for event, barrier in zip(events, barriers):
        environment = _environment(RuleBarrierModel.entry_from_event_state(event, state, {"barrier": 0.0}))
        related = [_related_by_rotation(entry, environment, rotations) for entry in tabulated]
        expected = 300.0 + 10 * related.index(True) if any(related) else 500.0
        assert barrier == expected
    assert sum(barrier != 500.0 for barrier in barriers) > 8


COMPILED_RULE_MODELS = {
    "constant": lambda: RuleBarrierModel.constant_barrier(300.0),
    "count local": lambda: RuleBarrierModel(
        rules=[{"species": "Na", "min_count": 5, "barrier": 420.0}, {"species": "X", "max_count": 2, "barrier": 250.0}],
        default_barrier=330.0,
    ),
    "count all and mobile": lambda: RuleBarrierModel(
        rules=[
            {"species": ["X", "P"], "sites": "all", "min_count": 6, "max_count": 7, "barrier": 410.0},
            {"species": [0], "sites": "all", "count": 8, "barrier": 260.0},
            {"species": "Na", "sites": "mobile", "count": 1, "barrier": 280.0},  # every possible hop
        ],
        default_barrier=350.0,
    ),
    "mobile count (one rule matches every allowed hop)": lambda: RuleBarrierModel(
        rules=[{"species": "Na", "sites": "mobile", "count": 2, "barrier": 500.0},
               {"species": "Na", "sites": "mobile", "count": 1, "barrier": 280.0}],
        default_barrier=350.0,
    ),
    "constant rule ends the list": lambda: RuleBarrierModel(
        rules=[{"species": "P", "min_count": 2, "barrier": 380.0}, {"type": "constant", "barrier": 310.0},
               {"species": "Na", "min_count": 0, "barrier": 1.0}],
    ),
}


@pytest.fixture(scope="module", params=[("site", (3, 3, 2)), ("hop", (3, 3, 2))], ids=["site", "hop"])
def rule_lattice(request):
    kind, shape = request.param
    lattice = kmcpy.LatticeStructure.from_cif(
        FILES / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif",
        {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True,
    ).make_supercell(shape)
    events = (kmcpy.HopEvents(cutoff=4.0, site="Na1") if kind == "site"
              else kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2"))).generate(lattice)
    return lattice, events


@pytest.mark.unit
@pytest.mark.parametrize("name", list(COMPILED_RULE_MODELS))
def test_compiled_rule_rates_equal_the_python_rules(rule_lattice, name):
    from kmcpy.models.base import BarrierModel
    from kmcpy.simulator.engine import KMCEngine

    lattice, events = rule_lattice
    model = COMPILED_RULE_MODELS[name]()
    simulation = kmcpy.Simulation(
        lattice, events=events, model=model,
        occupation=Occupation.random(lattice, {"Na": 0.7, "P": 0.4}, seed=3),
        temperature=600.0, attempt_frequency=1e13, kmc_passes=1, random_seed=1,
    )
    kmc = KMCEngine(simulation)
    assert model._batch_rates is not None
    assert model.compiled_rates(events=kmc.event_lib.events, settings=kmc.settings, state=kmc.state) is not None
    indices = np.arange(len(kmc.event_lib))
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(5):
        rng.shuffle(kmc.state.occupations[:])  # other occupations, same composition
        compiled = model.compute_rates(events=kmc.event_lib.events, event_indices=indices, settings=kmc.settings, state=kmc.state)
        python = BarrierModel.compute_rates(model, events=kmc.event_lib.events, event_indices=indices, settings=kmc.settings, state=kmc.state)
        np.testing.assert_array_equal(compiled, python)
        seen.update(np.unique(compiled[compiled > 0]).tolist())
    if name.startswith("count"):
        assert len(seen) >= 3  # several rules matched


@pytest.mark.integration
@pytest.mark.parametrize("name", ["constant", "count all and mobile"])
def test_compiled_rule_steps_match_python_steps(rule_lattice, name, monkeypatch):
    from kmcpy.models.base import BarrierModel
    from kmcpy.simulator.compiled_steps import CompiledSteps

    lattice, events = rule_lattice
    finals = []
    for compiled in (True, False):
        model = COMPILED_RULE_MODELS[name]()
        if not compiled:
            # Python steps with the Python rules.
            monkeypatch.setattr(CompiledSteps, "for_kmc", classmethod(lambda cls, kmc: None))
            monkeypatch.setattr(type(model), "compute_rates", BarrierModel.compute_rates)
        simulation = kmcpy.Simulation(
            lattice, events=events, model=model,
            occupation=Occupation.random(lattice, {"Na": 0.7, "P": 0.4}, seed=3),
            temperature=600.0, attempt_frequency=1e13, equilibration_passes=1, kmc_passes=4, random_seed=5,
        )
        results = simulation.run()
        monkeypatch.undo()
        finals.append(results)
    compiled_results, python_results = finals
    assert compiled_results.final_step == python_results.final_step
    assert compiled_results.final_time == python_results.final_time
    np.testing.assert_array_equal(compiled_results.final_displacement, python_results.final_displacement)
    assert compiled_results.final_occupation == python_results.final_occupation


USES_LOCAL_SITES = {
    "constant": False,
    "count local": True,
    "count all and mobile": True,
    "mobile count (one rule matches every allowed hop)": False,
    "constant rule ends the list": True,
}


@pytest.mark.unit
@pytest.mark.parametrize("name", list(COMPILED_RULE_MODELS))
def test_rules_that_read_only_end_sites_leave_local_sites_out_of_the_dependencies(rule_lattice, name, monkeypatch):
    from kmcpy.simulator.engine import KMCEngine

    lattice, events = rule_lattice
    model = COMPILED_RULE_MODELS[name]()
    assert model.uses_local_sites is USES_LOCAL_SITES[name]

    def run():
        simulation = kmcpy.Simulation(
            lattice, events=events, model=COMPILED_RULE_MODELS[name](),
            occupation=Occupation.random(lattice, {"Na": 0.7, "P": 0.4}, seed=3),
            temperature=600.0, attempt_frequency=1e13, equilibration_passes=1, kmc_passes=4, random_seed=5,
        )
        engine = KMCEngine(simulation)
        return engine, engine.run()

    engine, results = run()
    library = engine.event_lib
    offsets, dependencies = library.dependency_arrays()
    mobile = library.mobile_site_indices
    if not USES_LOCAL_SITES[name]:
        # Exactly the events sharing an end site.
        for event in range(0, len(library), 7):
            sharing = np.flatnonzero(np.isin(mobile, mobile[event]).any(axis=1))
            np.testing.assert_array_equal(dependencies[offsets[event]:offsets[event + 1]], sharing)
    # The same run as with the local sites in the dependencies.
    monkeypatch.setattr(RuleBarrierModel, "uses_local_sites", property(lambda self: True))
    wide_engine, wide = run()
    assert len(wide_engine.event_lib.dependency_arrays()[1]) >= len(dependencies)
    assert results.final_step == wide.final_step and results.final_time == wide.final_time
    np.testing.assert_array_equal(results.final_displacement, wide.final_displacement)
    assert results.final_occupation == wide.final_occupation


@pytest.mark.unit
def test_rule_subclasses_keep_the_local_sites():
    class OwnRules(RuleBarrierModel):
        pass

    assert RuleBarrierModel.constant_barrier(300.0).uses_local_sites is False
    assert OwnRules.constant_barrier(300.0).uses_local_sites is True


@pytest.mark.unit
def test_exact_rules_stay_in_python_and_share_geometry_matches(nasicon):
    supercell, state, events, _ = nasicon
    entry = RuleBarrierModel.entry_from_event_state(events[0], state, {"barrier": 123.0})
    model = RuleBarrierModel.from_exact_entries([entry], default_barrier=300.0)
    library = kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")).generate(supercell)
    model.initialize_state(state=state, event_library=library)
    assert model._batch_rates is None
    # Lattice translations share a geometry: far fewer matches than events.
    assert 0 < len(model._geometry_cache) < len(library) / 4
    values = [model.rule_value(event=event, state=state) for event in library.events]
    assert values == [model.rule_value(event=event, state=state) for event in events]
    assert 123.0 in values
