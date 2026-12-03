"""Tests for the system-file pattern language (conventions/patterns.py):
parsing, sequence matching with generic suits and clauses, the replay state
behind the conditions, the training-side enforcement (branches, F/GF, TO/
PENALTY discipline, layer replacement) and the alert rendering.

Seat arithmetic: dealer N, the caller after k fed calls is seat k % 4.
Hands are 'S.H.D.C' with real ranks; K&R values quoted below were checked
with conventions.kr_points.
"""

import pathlib
import tempfile

import numpy as np
import pytest

from bidding_dt.conventions import (AuctionReader, ConventionConfig,
                                    HandInfo, SystemEnforcer, match_first,
                                    parse_entry, parse_system_file,
                                    replay_state)
from bidding_dt.conventions.patterns import call_id_of, render_desc
from bidding_dt.data.vocab import VOCAB_SIZE, call_to_id, id_to_call

B = call_to_id
P, X, XX = "P", "X", "XX"


def ids(calls):
    return [B(c) for c in calls]


def feed_all(calls, dealer=0):
    r = AuctionReader(dealer, 0)
    for c in calls:
        r.feed(B(c))
    return r


def spec_of(*lines):
    f = pathlib.Path(tempfile.mkdtemp()) / "system.txt"
    f.write_text("\n".join(lines))
    return parse_system_file(f)


def make_enforcer(lines, overrides=None):
    spec = spec_of(*lines)
    cfg = ConventionConfig.from_overrides(overrides or {})
    return SystemEnforcer(spec, cfg), spec


def codes(vs):
    return sorted(v.code for v in vs)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def test_parse_entry_shapes():
    e = parse_entry("1X-1Y-2Z; X<Z = 5+X 4+Z p>16 F @2.0")
    assert e.pat == "1X-1Y-2Z" and e.anchored
    assert [(s.them, s.kind, s.level, s.denom) for s in e.steps] == [
        (False, "bid", 1, "X"), (False, "bid", 1, "Y"), (False, "bid", 2, "Z")]
    assert e.weight == 2.0 and not e.artificial
    assert e.flags == frozenset({"F"})
    assert len(e.branches) == 1
    assert [t.kind for t in e.branches[0]] == ["len", "len", "pts", "F"]
    assert e.checkable

    e = parse_entry("1X-(1Y)-2Z; Z<Y = 4+Z p>11.5 GF")
    assert [s.them for s in e.steps] == [False, True, False]
    assert e.flags == frozenset({"GF"}) and e.weight == 1.0

    e = parse_entry("1NT-2C = stayman ask: 4+H OR 4+S @!")
    assert len(e.branches) == 2
    assert [t.kind for t in e.branches[0]] == ["len"]
    assert [t.kind for t in e.branches[1]] == ["len"]
    assert e.text == "stayman ask" and e.rules == "4+H OR 4+S @!"
    assert e.artificial and not e.flags

    # clause atoms with tight "=" / ">=" must not split the description
    e = parse_entry("...-X; we_xx OR dbls_by_us>=2 OR gf OR their_bid>=4S"
                    " = PENALTY")
    assert not e.anchored and e.flags == frozenset({"PENALTY"})
    assert [g[0].kind for g in e.atoms] == ["cond", "cnt", "cond", "bidcmp"]
    assert e.atoms[3][0].call == B("4S")
    assert e.atoms[1][0].n == 2

    # tight "=" inside an atom next to a spaced description separator
    e = parse_entry("1X-...-2Y; first, bids_by_them=0 = 2/1: 4+Y GF")
    assert e.atoms[0][1].kind == "cnt" and e.atoms[0][1].n == 0
    assert e.desc == "2/1: 4+Y GF"

    # no description at all (suppresses the alert for matching calls)
    e = parse_entry("1H-2NT-3S")
    assert e.desc == "" and e.pat == "1H-2NT-3S"

    # DBL/RDBL spellings, colon clause separator, exact/range lengths
    e = parse_entry("...-DBL: balancing = takeout: TO")
    assert e.steps[-1].kind == "dbl"
    assert e.atoms[0][0].kind == "cond" and e.atoms[0][0].a == "balancing"
    e = parse_entry("2X = weak two: 6-7X p4-12 @! @0.1")
    tok_len, tok_pts = e.branches[0][0], e.branches[0][1]
    assert (tok_len.lo, tok_len.hi) == (6, 7)
    assert tok_pts.kind == "pts" and tok_pts.op == "range"
    assert e.weight == 0.1 and e.artificial

    # new step shapes: any level, negation, mid-pattern wildcard
    e = parse_entry("1X-...-?Y-!2Z = shapes:")
    kinds = [(s.kind, s.level, s.denom, s.negated) for s in e.steps]
    assert kinds == [("bid", 1, "X", False), ("any", 0, "", False),
                     ("bid", 0, "Y", False), ("bid", 2, "Z", True)]
    assert e.anchored

    with pytest.raises(ValueError):
        parse_entry("1Q-2X = nope")            # bad denom
    with pytest.raises(ValueError):
        parse_entry("1X = text @notanumber")   # bad attribute
    with pytest.raises(ValueError):
        parse_entry("1X; nonsense_atom = text")
    with pytest.raises(ValueError):
        parse_entry("...-X = TO PENALTY")       # both meanings
    with pytest.raises(ValueError):
        parse_entry("... = only wildcard")
    with pytest.raises(ValueError, match="invalid rule token"):
        parse_entry("1X = 5+X strong")        # free text without a colon
    with pytest.raises(ValueError, match="invalid rule token"):
        parse_entry("2C-2D-2N = rebid: p23+ balanced @0.5")


def test_call_id_of():
    assert call_id_of("4S") == B("4S")
    assert call_id_of("1NT") == B("1N")
    assert call_id_of("P") == B("P")
    assert call_id_of("DBL") == B("X")
    assert call_id_of("RDBL") == B("XX")
    with pytest.raises(ValueError):
        call_id_of("1X")   # variables are not literal calls


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

REV = parse_entry("1X-1Y-2Z; X<Z = 5+X 4+Z p>16 F @2.0")


def test_match_reverse_and_bindings():
    e, b = match_first([REV], 0, ids(["1C", P, "1H", P]), B("2D"))
    assert e is REV and (b["X"], b["Y"], b["Z"]) == (0, 2, 1)   # C < D
    # not a reverse: the new suit ranks below the opening
    assert match_first([REV], 0, ids(["1H", P, "1S", P]), B("2D"))[0] is None
    # opener's own-suit rebid is not it either
    assert match_first([REV], 0, ids(["1C", P, "1H", P]), B("2C"))[0] is None
    # leading passes are skipped (3rd-seat opening)
    e, b = match_first([REV], 0, ids([P, P, "1C", P, "1H", P]), B("2D"))
    assert e is REV and b["X"] == 0
    # opponents opened -> the anchored pattern must not fire for our calls
    assert match_first([REV], 0, ids(["1H", "1S"]), B("2C"))[0] is None
    # dealer E: 1D(E)-P-1S(W)-P-2H(E) is a reverse for E-W (D < H)
    e, b = match_first([REV], 1, ids(["1D", P, "1S", P]), B("2H"))
    assert e is REV and (b["X"], b["Y"], b["Z"]) == (1, 3, 2)


def test_match_distinctness_and_literals():
    # different variables bind pairwise-different suits
    e = parse_entry("1X-1Y = two suits:")
    assert match_first([e], 0, ids(["1C", P]), B("1D"))[0] is e
    assert match_first([e], 0, ids(["1C", P]), B("1C"))[0] is None
    # a repeated letter binds the same suit
    e = parse_entry("1X-2X = raise:")
    assert match_first([e], 0, ids(["1S", P]), B("2S"))[0] is e
    assert match_first([e], 0, ids(["1S", P]), B("2D"))[0] is None
    # a variable MAY bind a literal suit of the pattern -- XYZ over a 1C
    # opening needs exactly that; an explicit != clause excludes instead
    e = parse_entry("1X-1Y-1Z-2C = xyz relay:")
    assert match_first([e], 0,
                       ids(["1C", P, "1D", P, "1H", P]), B("2C"))[0] is e
    e = parse_entry("1H-2X; X!=H = artificial:")
    assert match_first([e], 0, ids(["1H", P]), B("2D"))[0] is e
    assert match_first([e], 0, ids(["1H", P]), B("2H"))[0] is None
    # fully literal sequences
    e = parse_entry("1H-2N-3S")
    assert match_first([e], 0, ids(["1H", P, "2N", P]), B("3S"))[0] is e
    assert match_first([e], 0, ids(["1H", P, "2N", P]), B("3D"))[0] is None


def test_wildcard_level_negation_and_mid_any():
    # ?Y = a suit at any level
    e = parse_entry("...-?Y = any level:")
    assert match_first([e], 0, ids(["1C", P]), B("3D"))[0] is e
    assert match_first([e], 0, ids(["1C", P]), B("3N"))[0] is None
    # !2D = any of our bids except 2D
    e = parse_entry("1X-1Y-1Z-2C-!2D = relay break:")
    pre = ["1C", P, "1D", P, "1H", P, "2C", P]
    assert match_first([e], 0, ids(pre), B("2H"))[0] is e
    assert match_first([e], 0, ids(pre), B("2D"))[0] is None
    assert match_first([e], 0, ids(pre), B("P"))[0] is None
    # a mid-pattern "..." absorbs any run of calls; without it an
    # intervening bid breaks the pattern
    e = parse_entry("1X-...-2X = raise later:")
    assert match_first([e], 0, ids(["1C", "1D"]), B("2C"))[0] is e
    e = parse_entry("1X-2X = raise directly:")
    assert match_first([e], 0, ids(["1C", "1D"]), B("2C"))[0] is None


def test_candidate_atoms():
    # jump: 1C-P-2D is a single "jump" (1D was available)
    e = parse_entry("...-2Z; jump=1 = jump shift:")
    assert match_first([e], 0, ids(["1C", P]), B("2D"))[0] is e
    assert match_first([e], 0, ids(["1C", P, "1D", P]), B("2D"))[0] is None
    e = parse_entry("...-2Z; jump=0 = cheapest:")
    assert match_first([e], 0, ids(["1C", P, "1D", P]), B("2D"))[0] is e
    # below=4H
    e = parse_entry("...-?Y; below=4H = below four hearts:")
    assert match_first([e], 0, ids(["1S", P]), B("4D"))[0] is e
    assert match_first([e], 0, ids(["1S", P]), B("4S"))[0] is None
    # level>=3
    e = parse_entry("...-?Z; level>=3 = high:")
    assert match_first([e], 0, ids(["1H"]), B("3C"))[0] is e
    assert match_first([e], 0, ids(["1H"]), B("2C"))[0] is None


def test_match_own_pass_not_skipped():
    # 1C(N) P P(S!) 1D(W) 1S(N): partner passed between our bids, so the
    # implicit opponent-pass skip must NOT turn this into 1X-1Y
    e = parse_entry("1X-1Y = two responses:")
    assert match_first([e], 0, ids(["1C", P, P, "1D"]), B("1S"))[0] is None
    # but opponent passes between our calls are skipped
    assert match_first([e], 0, ids(["1C", P]), B("1S"))[0] is e


def test_match_wildcard_and_parens():
    tail = parse_entry("...-2N = anywhere:")
    assert match_first([tail], 0,
                       ids(["1C", P, "1D", P, "1H", P]), B("2N"))[0] is tail
    # an anchored 2N only matches the opening
    open2n = parse_entry("2N = opening:")
    assert match_first([open2n], 0,
                       ids(["1C", P, "1D", P, "1H", P]), B("2N"))[0] is None
    assert match_first([open2n], 0, ids([P, P]), B("2N"))[0] is open2n
    # parenthesized steps match opponent calls only
    e = parse_entry("1X-(1Y)-2Z; Z<Y = GF")
    assert match_first([e], 0, ids(["1C", "1S"]), B("2D"))[0] is e   # D<S
    assert match_first([e], 0, ids(["1C", P]), B("2D"))[0] is None   # no overcall
    assert match_first([e], 0, ids(["1C", "1D"]), B("2H"))[0] is None  # H>D


def test_match_first_wins_in_file_order():
    a = parse_entry("...-X = first:")
    b = parse_entry("...-X = second:")
    assert match_first([a, b], 0, ids(["1H"]), B("X"))[0] is a
    assert match_first([b, a], 0, ids(["1H"]), B("X"))[0] is b


# ---------------------------------------------------------------------------
# Conditions (clause atoms over the replay state)
# ---------------------------------------------------------------------------

PEN = parse_entry("...-X; we_xx OR dbls_by_us>=2 OR gf OR their_bid>=4S"
                  " = PENALTY")
TO = parse_entry("...-X = TO")
DBLS = [PEN, TO]


def dbl_kind(calls, call="X", dealer=0):
    e, _ = match_first(DBLS, dealer, ids(calls), B(call))
    return sorted(e.flags)[0] if e else None


def test_double_conditions():
    assert dbl_kind(["1H"]) == "TO"
    assert dbl_kind(["1H", P, P]) == "TO"                  # balancing: still TO
    assert dbl_kind([P, "4S"]) == "PENALTY"                # their 4S
    assert dbl_kind([P, "4N"]) == "PENALTY"                # 4N ranks above 4S
    assert dbl_kind([P, "3S"]) == "TO"                     # below 4S
    # our side redoubled earlier: 1H(N) X(E) XX(S) 2D(W) P P, S doubles again
    assert dbl_kind(["1H", X, XX, "2D", P, P]) == "PENALTY"
    # our side already doubled twice: 1C 1H X(S#1) 2D X(N#2) 2H X(S -> penalty)
    assert dbl_kind(["1C", "1H", X, "2D", X, "2H"]) == "PENALTY"
    # ... one prior double is not enough (candidate is E's double here)
    assert dbl_kind(["1C", "1H", X, "2D", P]) == "TO"
    # file-defined GF: 1C-2D marked GF, a later double is penalty
    gf_entry = parse_entry("1X-2Y; Y>X = GF")
    seq = ["1C", P, "2D", "2H", "3C", "3H"]
    e, _ = match_first([gf_entry, PEN, TO], 0, ids(seq), B("X"))
    assert e is PEN


def test_state_conditions():
    st = replay_state(DBLS, 0, ids(["1H", P, P]))
    assert st.passes_since_bid == 2 and st.activity[1] == 0
    e = parse_entry("...-1S; balancing = balance seat:")
    assert match_first([e], 0, ids(["1H", P, P]), B("1S"))[0] is e
    e = parse_entry("...-1S; uncontested = quiet:")
    assert match_first([e], 0, ids(["1H", P, P]), B("1S"))[0] is None
    assert match_first([e], 0, ids([P, P]), B("1S"))[0] is e
    # passed hand: E passed first, then overcalls 1S when it comes around
    e = parse_entry("...-1S; passed = we passed:")
    assert match_first([e], 0, ids([P, P, "1C", P, P]), B("1S"))[0] is e
    assert match_first([e], 0, ids(["1C", P]), B("1S"))[0] is None
    # our side has bid at 1C+: S doubles/bids after N opened
    e = parse_entry("...-2D; our_bid>=1C = we opened:")
    assert match_first([e], 0, ids(["1C", "1H"]), B("2D"))[0] is e
    assert match_first([e], 0, ids(["1H"]), B("2D"))[0] is None


# ---------------------------------------------------------------------------
# Enforcement
# ---------------------------------------------------------------------------

def test_reverse_hand_enforcement():
    enf, _ = make_enforcer([REV.raw])
    r = feed_all(["1C", P, "1H", P])
    # 5+C 4+D, K&R 23.4: clean reverse
    vs = enf.check(r, 0, HandInfo("A92.5.AKJ4.AKJ32"), B("2D"))
    assert codes(vs) == []
    # only 4 clubs -> violates 5+X
    vs = enf.check(r, 0, HandInfo("AK92.5.AKJ4.AKJ3"), B("2D"))
    assert codes(vs) == ["pat:1X-1Y-2Z"]
    # 5+C 4+D but K&R 9.2 -> violates p>16
    vs = enf.check(r, 0, HandInfo("982.5.AK42.98543"), B("2D"))
    assert codes(vs) == ["pat:1X-1Y-2Z"]


def test_or_branches_stayman():
    enf, _ = make_enforcer(["1N-2C = stayman ask: 4+H OR 4+S @1.0"])
    r = feed_all(["1N", P])
    # 4 hearts, no spade: branch 1 satisfied
    assert enf.check(r, 2, HandInfo("982.AK42.543.982"), B("2C")) == []
    # 4 spades, no heart: branch 2 satisfied
    assert enf.check(r, 2, HandInfo("AK42.982.543.982"), B("2C")) == []
    # neither major: no branch fits
    vs = enf.check(r, 2, HandInfo("982.543.AK42.KJ4"), B("2C"))
    assert codes(vs) == ["pat:1N-2C"]


def test_wildcard_branch_is_lenient():
    enf, _ = make_enforcer(["2H = weak two: OR p15-17 @1.0"])
    r = feed_all([])
    # branch 1 has no checkable token -> any hand passes
    assert enf.check(r, 0, HandInfo("AKQ.AKQ.AKQ.AKQJ"), B("2H")) == []


def test_entry_replaces_rule_checks():
    # the file redefines 1NT as 10-12: a 10.9 K&R balanced hand is CLEAN by
    # the file and must not also eat the layer-1 open_1nt_range (15-17)
    enf, _ = make_enforcer(["1NT = p10-12 balanced @1.0"])
    r = feed_all([])
    vs = enf.check(r, 0, HandInfo("KJ4.Q82.AJ62.Q82"), B("1N"))
    assert codes(vs) == []
    # a 14.0 K&R hand is outside the file's range -> pat violation only
    vs = enf.check(r, 0, HandInfo("AJ74.KQ6.AJ7.654"), B("1N"))
    assert codes(vs) == ["pat:1NT"]


def test_alert_only_entry_keeps_rule_checks():
    enf, _ = make_enforcer(["1NT = p10-12 balanced @0"])
    r = feed_all([])
    # weight 0: the file entry never enforces, layer 1 (15-17) still does
    vs = enf.check(r, 0, HandInfo("KJ4.Q82.AJ62.Q82"), B("1N"))
    assert codes(vs) == ["open_1nt_range"]


def test_f_pass_discipline():
    enf, _ = make_enforcer([REV.raw])
    junk = HandInfo("982.543.652.9872")
    # N's reverse (F) -> S passing it is a violation
    r = feed_all(["1C", P, "1H", P, "2D", P])
    vs = enf.check(r, 2, junk, B("P"))
    assert "f_pass" in codes(vs)
    # an opponent bid in between releases the force
    r = feed_all(["1C", P, "1H", P, "2D", "2H"])
    vs = enf.check(r, 2, junk, B("P"))
    assert "f_pass" not in codes(vs)
    # after the partner (S) bid 2H the force is consumed; N may pass
    r = feed_all(["1C", P, "1H", P, "2D", P, "2H", P])
    vs = enf.check(r, 0, HandInfo("A92.5.AKJ4.AKJ32"), B("P"))
    assert "f_pass" not in codes(vs)


def test_file_gf_is_terminal_and_not_duplicated():
    enf, _ = make_enforcer(["1N-2C = artificial checkback: GF @1.0"])
    # the per-call check NEVER emits gf_pass -- not even on a pass below game
    # with the file-defined GF live (that used to punish forcing passes)
    r = feed_all(["1N", P, "2C", P])
    vs = enf.check(r, 0, HandInfo("982.543.652.9872"), B("P"))
    assert "gf_pass" not in codes(vs)
    # the file GF latches into the sticky reader flag (fold_state)...
    calls = ids(["1N", P, "2C", P, P, P])
    st = enf.state(0, calls)
    assert st.reader.gf_outstanding[0]
    # ...and is judged terminally: N-S declared an undoubled 2C partscore,
    # so the side's LAST pass (N at index 4) is the single penalized call
    from bidding_dt.conventions import terminal_gf_violations
    term = terminal_gf_violations(st.reader, enf.cfg)
    assert [(s, i) for s, i, _ in term] == [(0, 4)]

    # structural GF (2/1) with NO file entry -> exactly one terminal gf_pass
    # (not doubled up between the structural and file layers)
    enf2, _ = make_enforcer(["kr_tolerance = 1.0"])
    st2 = enf2.state(0, ids(["1C", P, "2D", P, P, P]))
    term2 = terminal_gf_violations(st2.reader, enf2.cfg)
    assert [(s, i) for s, i, _ in term2] == [(0, 4)]
    assert [v.code for _, _, v in term2] == ["gf_pass"]


def test_to_pass_discipline():
    enf, _ = make_enforcer([PEN.raw, TO.raw])
    # E doubled our 1H (TO); W (partner) passing without a trump stack
    r = feed_all(["1H", X, P])
    vs = enf.check(r, 3, HandInfo("982.543.AK42.KJ4"), B("P"))
    assert "to_pass" in codes(vs)
    # with 4+ hearts the conversion is fine
    vs = enf.check(r, 3, HandInfo("982.KJ42.A42.982"), B("P"))
    assert "to_pass" not in codes(vs)
    # the doubler's side opponent passing is not a conversion of OUR double
    r = feed_all(["1H", X, P, P])
    vs = enf.check(r, 0, HandInfo("982.543.AK42.KJ4"), B("P"))
    assert "to_pass" not in codes(vs)


def test_penalty_pull_discipline():
    enf, _ = make_enforcer([PEN.raw, TO.raw], overrides={"overcall": 0.0})
    # their 4S -> our X is PENALTY; partner pulling with 3 spades is wrong
    r = feed_all([P, "4S", X, P])
    vs = enf.check(r, 0, HandInfo("KQ2.5.AK982.9842"), B("5C"))
    assert "penalty_pull" in codes(vs)
    # with a singleton spade the pull is fine
    vs = enf.check(r, 0, HandInfo("5.4.AK9842.AK982"), B("5C"))
    assert "penalty_pull" not in codes(vs)


def test_doubler_hand_not_checked_under_to():
    # a TO entry with weight>0 replaces the layer-1 takeout_double check:
    junk = HandInfo("92.543.6542.AKQJ")     # 2 spades, K&R 10.0
    enf, _ = make_enforcer([PEN.raw, TO.raw])
    r = feed_all(["1H"])
    vs = enf.check(r, 1, junk, B("X"))
    assert "takeout_double" not in codes(vs)
    # without the file entry the rule fires
    enf2, _ = make_enforcer(["kr_tolerance = 1.0"])
    vs = enf2.check(r, 1, junk, B("X"))
    assert "takeout_double" in codes(vs)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def test_render_desc():
    e, b = match_first([REV], 0, ids(["1C", P, "1H", P]), B("2D"))
    assert render_desc(e, b) == "5+ ♣ 4+ ♦ 16+ pts forcing"
    e = parse_entry("1NT-2C = stayman ask: 4+H OR 4+S @! @1.0")
    _, b = match_first([e], 0, ids(["1N", P]), B("2C"))
    assert render_desc(e, b) == "stayman ask 4+ ♥ or 4+ ♠"
    e = parse_entry("...-X = takeout: TO")
    assert render_desc(e, {}) == "takeout takeout"
    e = parse_entry("2X = weak two: 6-7X p4-12")
    _, b = match_first([e], 0, [], B("2S"))
    assert render_desc(e, b) == "weak two 6-7 ♠ 4-12 pts"


def test_alert_for_call_priority_and_suppression():
    spec = spec_of(
        "1N = p15-17 balanced",
        "1N = p10-12 balanced @1.0",
    )
    r = feed_all([])
    # first match wins in file order
    assert spec.alert_for_call(r, B("1N")) == "15-17 pts balanced"
    spec2 = spec_of("1N = @0")               # matched but empty: no alert
    assert spec2.alert_for_call(r, B("1N")) is None
    spec3 = spec_of("2X = weak two: 6-7X")
    assert spec3.alert_for_call(r, B("1N")) is None   # nothing matches


def test_spec_params_and_settings():
    spec = spec_of("kr_tolerance = 0.75",
                   "to_pass_min_len = 5", "f_pass_weight = 1.0",
                   "", "1X = opening:")
    cfg = spec.config()
    assert cfg.kr_tolerance == 0.75
    assert not hasattr(cfg, "to_pass_min_len")       # filtered from the cfg
    p = spec.spec_params
    assert p["to_pass_min_len"] == 5 and p["f_pass_weight"] == 1.0
    assert p["penalty_pull_max_len"] == 2            # default kept
    enf = SystemEnforcer(spec, cfg)
    assert enf.to_len == 5 and enf.f_w == 1.0
    assert len(spec.entries) == 1


def test_enforcement_direct():
    enf, _ = make_enforcer(["1X = 5+X p>10 @1.0"])
    r = feed_all([])
    # opening 1S with 5 spades and plenty of values: clean
    assert enf.check(r, 0, HandInfo("AK982.54.AK42.K9"), B("1S")) == []
    # only 3 spades: violates 5+X (the entry replaces the built-in checks)
    vs = enf.check(r, 0, HandInfo("AK9.54.AKJ42.K98"), B("1S"))
    assert codes(vs) == ["pat:1X"]


def test_entry_index_matches_full_match():
    """The last-call index must not change first-match semantics."""
    enf, spec = make_enforcer([
        "1N-2C = stayman ask: 4+H OR 4+S @!",
        "1X-1Y-2Z; X<Z = reverse: 5+X 4+Z p>16 F @2.0",
        "...-X = TO",
        "1X-...-2Y; first, jump=1 = jump shift:",
        "1X-...-?Y-!2Z = shapes:",
    ])
    for calls in ([], ["1C"], ["1N", P], ["1C", P, "1H", P]):
        ids_ = ids(calls)
        state = enf.state(0, ids_)
        for action in range(1, VOCAB_SIZE):
            got, _ = enf.match(0, ids_, action)
            want, _ = match_first(spec.entries, 0, ids_, action, state=state)
            assert (got is None) == (want is None), (calls, id_to_call(action))
            if got is not None:
                assert got.pat == want.pat


def test_special_tokens():
    # no4M: a 1NT response withholding a biddable 4-card major
    enf, _ = make_enforcer(["1X-1N = p5-12 no4M @1.0"])
    r = feed_all(["1C", P])
    vs = enf.check(r, 2, HandInfo("982.AK42.543.982"), B("1N"))
    assert codes(vs) == ["pat:1X-1N"]          # 4 hearts, 1H was biddable
    r = feed_all(["1H", P])
    vs = enf.check(r, 2, HandInfo("982.AK42.543.982"), B("1N"))
    assert codes(vs) == []                     # hearts no longer biddable

    # noLong5M: opening 1D with a longer 5-card major
    enf, _ = make_enforcer(["1D = 3+D noLong5M openp @1.0"])
    r = feed_all([])
    vs = enf.check(r, 0, HandInfo("AK982.54.AK42.K9"), B("1D"))
    assert codes(vs) == ["pat:1D"]
    vs = enf.check(r, 0, HandInfo("KQ98.543.AK42.KQ"), B("1D"))
    assert codes(vs) == []                     # 4 spades: no 5-card major

    # 8+any / 6+any 2top / p-tokens as OR branches (strong 2C)
    enf, _ = make_enforcer(
        ["2C = p>20.5 OR 8+any OR 6+any 2top p>16.5 @1.0"])
    r = feed_all([])
    # K&R 18.2, 6 spades with KQ: the third branch saves it
    assert enf.check(r, 0, HandInfo("KQ9872.54.A4.AK4"), B("2C")) == []
    # 6 spades without 2 top honours, weak: no branch fits
    vs = enf.check(r, 0, HandInfo("Q98752.54.A4.KJ4"), B("2C"))
    assert codes(vs) == ["pat:2C"]

    # stop: 1NT overcall without a stopper in their suit
    enf, _ = make_enforcer(
        ["...-1N; !we_bid, notopening = p14.5-18.5 stop @1.0"])
    r = feed_all(["1H"])
    vs = enf.check(r, 1, HandInfo("KQJ4.654.QJ.AKQ4"), B("1N"))
    assert codes(vs) == ["pat:...-1N"]         # 16.6 K&R but no heart stop
    vs = enf.check(r, 1, HandInfo("KQJ4.K54.Q8.AKQ4"), B("1N"))
    assert codes(vs) == []                     # heart king = stopper

    # kc: RKCB step responses count aces + the trump king
    enf, _ = make_enforcer(["...-4N-(P)-5C; we_bid = kc=0/3 @1.0"])
    r = feed_all(["1S", P, "2S", P, "4N", P])
    assert enf.check(r, 2, HandInfo("AKQ92.54.A4.KQ98"), B("5C")) == []
    vs = enf.check(r, 2, HandInfo("98752.54.A4.KQ98"), B("5C"))
    assert codes(vs) == ["pat:...-4N-(P)-5C"]  # 1 keycard, not 0/3


def test_context_refs():
    # T = our side's last suit
    e = parse_entry("...-4N; we_bid = RKCB for {T}:")
    ent, b = match_first([e], 0, ids(["1S", P, "2S", P]), B("4N"))
    assert ent is e and b["T"] == 3
    assert render_desc(e, b) == "RKCB for ♠"
    # L = the opponents' last suit
    e = parse_entry("...-?Y; Y=L = cuebid of {L}:")
    ent, b = match_first([e], 0, ids(["1H"]), B("2H"))
    assert ent is e and b["L"] == 2 and b["Y"] == 2
    assert render_desc(e, b) == "cuebid of ♥"
    # P = partner's last suit
    e = parse_entry("...-?Y; partnerbid, Y!=P = short {Y} fit {P}:")
    ent, b = match_first([e], 0, ids(["1S", P]), B("4D"))
    assert ent is e and b["P"] == 3
    assert render_desc(e, b) == "short ♦ fit ♠"
    # O = the other major of the candidate's major
    e = parse_entry("1N-2C-2D-3X; X>=H = 4+X 5+O")
    ent, b = match_first([e], 0, ids(["1N", P, "2C", P, "2D", P]), B("3H"))
    assert ent is e and b["O"] == 3
    assert render_desc(e, b) == "4+ ♥ 5+ ♠"


def test_new_conditions():
    e = parse_entry("...-1N; opener = rebid:")
    assert match_first([e], 0, ids(["1C", P, "1D", P]), B("1N"))[0] is e
    assert match_first([e], 0, ids(["1C", P]), B("1N"))[0] is None
    e = parse_entry("...-2S; fourth = fourth suit:")
    assert match_first([e], 0,
                       ids(["1C", P, "1H", P, "2D", P]), B("2S"))[0] is e
    assert match_first([e], 0, ids(["1C", P, "1H", P]), B("2S"))[0] is None
    e = parse_entry("...-2C; noxyz = not xyz:")
    assert match_first([e], 0,
                       ids(["1C", P, "1D", P, "1H", P]), B("2C"))[0] is None
    assert match_first([e], 0, ids(["1C", "1S", "1H", P]), B("2C"))[0] is e
    e = parse_entry("...-2S; newsuit = new suit for hero:")
    assert match_first([e], 0, ids(["1C", P]), B("2S"))[0] is e
    assert match_first([e], 0, ids(["1S", P, "1D", P]), B("2S"))[0] is None
    e = parse_entry("1X-...-2Y; first, bids_by_them=0 = 2/1:")
    assert match_first([e], 0, ids(["1C", P]), B("2D"))[0] is e
    assert match_first([e], 0, ids(["1C", X]), B("2D"))[0] is e   # X is no bid
    assert match_first([e], 0, ids(["1C", "1H"]), B("2D"))[0] is None


# ---------------------------------------------------------------------------
# Regressions for the pattern-engine bugs fixed alongside the system rewrite
# ---------------------------------------------------------------------------

def test_pass_step_skips_opponent_pass():
    """A pattern ending in a bare P must skip the opponent's intervening pass.

    An opponent always acts between partner's bid and our pass, so without the
    skip `1X-P` (passing an opening) and `...-2C-2D-P` (the XYZ diamond
    signoff) could never match a real auction.
    """
    e = parse_entry("1X-P = pass of the opening: @2.0")
    # 1S(N) - P(E, opponent) - P(S, the described pass): must match
    assert match_first([e], 0, ids(["1S", P]), B("P"))[0] is e
    # an intervening opponent BID (not a pass) breaks it
    assert match_first([e], 0, ids(["1S", "1N"]), B("P"))[0] is None
    # the XYZ signoff: ...-2C-2D-P with the opponent's pass skipped
    s = parse_entry("1X-1Y-1Z-2C-2D-P = diamond signoff: @2.5")
    pre = ["1C", P, "1D", P, "1H", P, "2C", P, "2D", P]
    assert match_first([s], 0, ids(pre), B("P"))[0] is s


def test_negated_description_token():
    """`!stop` / `!balanced` invert a checkable token (the file's Lebensohl
    cuebid wants NO stopper); a negated token must not silently become text."""
    enf, _ = make_enforcer(["(2H)-X-3H = 4+S p>11 !stop @2.0"])
    r = feed_all(["2H", X, P], dealer=1)
    # 4 spades, NO heart stopper, 11+ K&R -> clean
    assert enf.check(r, 0, HandInfo("KQ74.863.A52.K84"), B("3H")) == []
    # same shape but WITH a heart stopper -> violates !stop
    vs = enf.check(r, 0, HandInfo("KQ74.A63.A52.K84"), B("3H"))
    assert codes(vs) == ["pat:(2H)-X-3H"]
    # the token is parsed as a negated stopper, not free text
    e = parse_entry("X = !stop !balanced")
    assert [t.kind for t in e.branches[0]] == ["stop", "bal"]
    assert all(t.negated for t in e.branches[0])


def test_suspicious_token_lint():
    """Misspelled enforcement tokens are flagged, not silently ignored."""
    from bidding_dt.conventions.patterns import suspicious_token
    assert suspicious_token("kc=3/0") is not None      # should be kc=0/3
    assert suspicious_token("kc=0/3") is None          # valid
    assert suspicious_token("S>=4") is not None        # belongs in a clause
    assert suspicious_token("4+S") is None             # valid length token
    assert suspicious_token("p>11") is None            # valid points token
    assert suspicious_token("slam") is None            # ordinary free text
    # parse_system_file collects the warnings on the spec
    spec = spec_of("1X = RKCB response kc=3/0: @!")
    assert spec.warnings and "kc=" in spec.warnings[0]


def test_slash_alternative_steps():
    """/" separates alternative calls for ONE pattern step: "(P/X/1D)" is
    their pass, double or 1D; "1S/2C" is either of our calls."""
    e = parse_entry("1X-(P/X/1D)-1Y = response: 4+Y @1.0")
    alt = e.steps[1]
    assert alt.kind == "alt" and alt.them
    assert [(a.kind, a.level, a.denom) for a in alt.alts] == \
        [("pass", 0, ""), ("dbl", 0, ""), ("bid", 1, "D")]
    assert match_first([e], 0, ids(["1C", P]), B("1H"))[0] is e
    assert match_first([e], 0, ids(["1C", X]), B("1H"))[0] is e
    assert match_first([e], 0, ids(["1C", "1D"]), B("1H"))[0] is e
    assert match_first([e], 0, ids(["1C", "1S"]), B("1H"))[0] is None
    assert match_first([e], 0, ids(["1C", XX]), B("1H"))[0] is None

    # our-side alternatives: partner overcalled 1S or 2C, we bid 2D
    e2 = parse_entry("(1X)-1S/2C-2D = cuebid raise: 4+D @1.0")
    assert not e2.steps[1].them
    # dealer E: (1H by W), 1S/2C by N, opponent pass, 2D by S
    assert match_first([e2], 1, ids(["1H", "1S", P]), B("2D"))[0] is e2
    assert match_first([e2], 1, ids(["1H", "2C", P]), B("2D"))[0] is e2
    assert match_first([e2], 1, ids(["1H", "2H", P]), B("2D"))[0] is None

    # suit variables bind through the alternative that matched
    e3 = parse_entry("(1X/1Y)-2X = their-suit raise: 3+X @1.0")
    _, b = match_first([e3], 1, ids(["1C"]), B("2C"))
    assert b is not None and b["X"] == 0                 # X bound to clubs
    assert match_first([e3], 1, ids(["1C"]), B("2D"))[0] is None
    # a FAILED alternative must not leak its binding into the next one
    _, b = match_first([e3], 1, ids(["1D"]), B("2D"))
    assert b is not None and b["X"] == 1                 # rebound to diamonds

    # last-step index keeps working when the CANDIDATE step is an alt group
    enf, spec = make_enforcer(
        ["1X-1Y-2N/3N; opener = invitational: p10-12 @1.0"])
    got, _ = enf.match(0, ids(["1C", P, "1H", P]), B("2N"))
    assert got is spec.entries[0]
    got, _ = enf.match(0, ids(["1C", P, "1H", P]), B("3N"))
    assert got is spec.entries[0]
    got, _ = enf.match(0, ids(["1C", P, "1H", P]), B("2D"))
    assert got is None

    # enforcement uses the rules whichever alternative matched
    enf, _ = make_enforcer(["1X-(P/X)-1Y = response: 4+Y p>6 @1.0"])
    r = feed_all(["1C", P])
    assert enf.check(r, 2, HandInfo("982.AK42.543.982"), B("1H")) == []
    assert codes(enf.check(r, 2, HandInfo("982.543.AK42.KJ4"), B("1H"))) == \
        ["pat:1X-(P/X)-1Y"]
    r = feed_all(["1C", X])
    assert codes(enf.check(r, 2, HandInfo("982.543.AK42.KJ4"), B("1H"))) == \
        ["pat:1X-(P/X)-1Y"]

    # malformed alternatives
    with pytest.raises(ValueError, match="bad pattern step"):
        parse_entry("1X-(P/...)-1Y = x:")
    with pytest.raises(ValueError, match="bad pattern step"):
        parse_entry("1X-(P/(1D))-1Y = x:")
    with pytest.raises(ValueError, match="bad pattern step"):
        parse_entry("1X-/1Y = x:")


def test_desc_text_rules_split():
    """Description = "HUMAN TEXT: RULES": text before the first ":" is free
    alert text, everything after it must parse as rule tokens."""
    e = parse_entry("1X-1Y-2Z; X<Z = reverse: 5+X 4+Z p>16 F @2.0")
    assert e.text == "reverse"
    assert e.rules == "5+X 4+Z p>16 F @2.0"
    assert e.desc == "reverse: 5+X 4+Z p>16 F @2.0"      # kept for rendering
    # no colon: the whole description is rules
    e = parse_entry("1N = p15-17 balanced")
    assert e.text == "" and e.rules == "p15-17 balanced"
    # text-only descriptions end with the colon; attrs stay line-level
    e = parse_entry("...-6X = small slam to play: @0")
    assert e.text == "small slam to play" and e.weight == 0.0
    assert e.branches == ((),) and not e.checkable
    # a leading OR keeps an empty (wildcard) first branch
    e = parse_entry("2H = weak two: OR p15-17 @1.0")
    assert e.branches[0] == () and len(e.branches) == 2

    # free text where rules belong is a hard error, not inert text
    with pytest.raises(ValueError, match="invalid rule token 'weak'"):
        parse_entry("2X = 5-7X weak two strong @0.5")
    with pytest.raises(ValueError, match="invalid rule token 'p23\\+'"):
        parse_entry("2C-2D-2N = strong 2C rebid: p23+ balanced @0.5")
    with pytest.raises(ValueError, match="invalid rule token 'and'"):
        parse_entry("1N-2C-2D-3H = smolen: 4+H and 5+S GF @!")

    # a checkable token in the human text is warned about (never enforced)
    spec = spec_of("1X = shows 5+X: p>16 F")
    assert any("not enforced" in w for w in spec.warnings)
    # ...but F/GF words inside labels are not (common naming: "GF jump shift")
    spec = spec_of("1X-1Y-2Z; Z>Y = GF jump shift: p>17.5 GF @1.0")
    assert not spec.warnings


def test_bidcmp_operators():
    """their_bid/our_bid accept >=, <=, >, <, = against the side's HIGHEST bid
    so far (0 when it has not bid); below= stays candidate-relative."""
    # dealer N; N passes, E (them) bids, S (us) is the candidate 2N
    le = parse_entry("...-2N; their_bid<=2H = low: p>10")
    ge = parse_entry("...-2N; their_bid>=2S = high: p>10")
    # their 1S/2H are at-or-below 2H; 2S/3C are at-or-above 2S
    assert match_first([le], 0, ids([P, "1S"]), B("2N"))[0] is le
    assert match_first([le], 0, ids([P, "2H"]), B("2N"))[0] is le   # boundary
    assert match_first([le], 0, ids([P, "2S"]), B("2N"))[0] is None
    assert match_first([ge], 0, ids([P, "2S"]), B("2N"))[0] is ge   # boundary
    assert match_first([ge], 0, ids([P, "3C"]), B("2N"))[0] is ge
    assert match_first([ge], 0, ids([P, "1S"]), B("2N"))[0] is None

    # strict > and <
    gt = parse_entry("...-2N; their_bid>2H = over: p>10")
    lt = parse_entry("...-2N; their_bid<2H = under: p>10")
    assert match_first([gt], 0, ids([P, "2S"]), B("2N"))[0] is gt
    assert match_first([gt], 0, ids([P, "2H"]), B("2N"))[0] is None
    assert match_first([lt], 0, ids([P, "1S"]), B("2N"))[0] is lt
    assert match_first([lt], 0, ids([P, "2H"]), B("2N"))[0] is None

    # exact "=" on their highest bid
    eq = parse_entry("...-2N; their_bid=1S = exact: p>10")
    assert match_first([eq], 0, ids([P, "1S"]), B("2N"))[0] is eq
    assert match_first([eq], 0, ids([P, "2S"]), B("2N"))[0] is None

    # silent opponents: their high is 0 -> <=X true, >=X false, =X false
    quiet_le = parse_entry("...-1N; their_bid<=2H = quiet: p>10")
    quiet_ge = parse_entry("...-1N; their_bid>=1C = loud: p>10")
    assert match_first([quiet_le], 0, ids(["1C", P]), B("1N"))[0] is quiet_le
    assert match_first([quiet_ge], 0, ids(["1C", P]), B("1N"))[0] is None

    # our_bid reads OUR side's high (dealer N opens 1C = us; S is candidate)
    ours = parse_entry("...-1N; our_bid>=1C = we opened: p>10")
    assert match_first([ours], 0, ids(["1C", P]), B("1N"))[0] is ours

    # "!their_bid>=2S" is exactly "their_bid<=2H" (2S is the id after 2H)
    neg = parse_entry("...-2N; !their_bid>=2S = low2: p>10")
    for tc in ("1S", "2H", "2S", "3C", "4S"):
        assert (match_first([neg], 0, ids([P, tc]), B("2N"))[0] is neg) == \
               (match_first([le], 0, ids([P, tc]), B("2N"))[0] is le), tc

    # below= is still candidate-relative and "=" only
    assert parse_entry("...-?Y; below=4H = cheap: p>10").atoms[0][0].kind \
        == "below"
    with pytest.raises(ValueError, match="bad clause atom"):
        parse_entry("...-?Y; below<=4H = cheap: p>10")
    with pytest.raises(ValueError, match="bad clause atom"):
        parse_entry("...-2N; their_bid~2H = bogus: p>10")
