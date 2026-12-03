package main

import (
	"strings"
	"testing"
)

// ---- helpers mirroring tests/test_patterns.py ----

func mustEntries(t *testing.T, lines ...string) []*patEntry {
	t.Helper()
	out := make([]*patEntry, 0, len(lines))
	for _, l := range lines {
		e, err := parseEntryLine(l)
		if err != nil {
			t.Fatalf("parseEntryLine(%q): %v", l, err)
		}
		out = append(out, e)
	}
	return out
}

// matchAt folds the prefix through the pattern state (like the live walk in
// callAlerts does) and matches the candidate call.
func matchAt(t *testing.T, entries []*patEntry, dealer int, calls []string,
	call string) (*patEntry, map[byte]int) {
	t.Helper()
	st := newMatchState(dealer)
	for i, c := range calls {
		id, ok := vocabID(c)
		if !ok {
			t.Fatalf("bad call %q", c)
		}
		foldState(entries, dealer, st, i, int(id))
	}
	act, ok := vocabID(call)
	if !ok {
		t.Fatalf("bad call %q", call)
	}
	return matchFirst(entries, dealer, st.reader.calls, int(act), st)
}

const (
	revLine = "1X-1Y-2Z; X<Z = 5+X 4+Z p>16 F @2.0"
	penLine = "...-X; we_xx OR dbls_by_us>=2 OR gf OR their_bid>=4S = PENALTY"
	toLine  = "...-X = TO"
)

func TestPatternParse(t *testing.T) {
	e := mustEntries(t, revLine)[0]
	if e.pat != "1X-1Y-2Z" || !e.anchored || e.weight != 2.0 || e.artificial {
		t.Fatalf("reverse entry wrong: %+v", e)
	}
	if len(e.steps) != 3 || e.steps[0].them || e.steps[0].kind != stepBid ||
		e.steps[0].level != 1 || e.steps[0].denom != 'X' {
		t.Fatalf("steps wrong: %+v", e.steps)
	}
	if !e.flagF || e.flagGF || e.flagTO || e.flagPen {
		t.Errorf("flags wrong: %+v", e)
	}

	// the ">=" inside the clause must not be mistaken for the description "="
	e = mustEntries(t, penLine)[0]
	if e.anchored || !e.flagPen || len(e.atomGroups) != 4 {
		t.Fatalf("penalty entry wrong: %+v", e)
	}
	g := e.atomGroups
	if g[0][0].kind != atomCond || g[0][0].cond != condWeXX ||
		g[1][0].kind != atomCnt || g[1][0].n != 2 ||
		g[2][0].kind != atomCond || g[2][0].cond != condGF ||
		g[3][0].kind != atomBidcmp || g[3][0].call != int(mustID(t, "4S")) {
		t.Errorf("atom groups wrong: %+v", g)
	}

	// tight "=" inside an atom next to the spaced description separator
	e = mustEntries(t, "1X-...-2Y; first, bids_by_them=0 = 2/1: 4+Y GF")[0]
	if e.atomGroups[0][1].kind != atomCnt || e.atomGroups[0][1].n != 0 ||
		e.atomGroups[0][1].cntWhat != 'b' || !e.flagGF {
		t.Errorf("bids atom wrong: %+v", e.atomGroups)
	}
	if e.desc != "2/1: 4+Y GF" {
		t.Errorf("desc wrong: %q", e.desc)
	}

	// parens, OR branches, attributes, ranges, no description
	e = mustEntries(t, "1X-(1Y)-2Z; Z<Y = 4+Z p>11.5 GF")[0]
	if !e.steps[1].them || !e.flagGF || e.weight != 1.0 {
		t.Errorf("competition entry wrong: %+v", e)
	}
	e = mustEntries(t, "1NT-2C = stayman ask: 4+H OR 4+S @!")[0]
	if !e.artificial || e.steps[0].denom != 'N' {
		t.Errorf("stayman entry wrong: %+v", e)
	}
	e = mustEntries(t, "2X = weak two: 6-7X p4-12 @! @0.1")[0]
	if e.weight != 0.1 || !e.artificial {
		t.Errorf("weak two entry wrong: %+v", e)
	}
	e = mustEntries(t, "1H-2NT-3S")[0]
	if e.desc != "" || e.pat != "1H-2NT-3S" {
		t.Errorf("no-desc entry wrong: %+v", e)
	}

	// new step shapes: any level, negation, mid-pattern wildcard
	e = mustEntries(t, "1X-...-?Y-!2Z = shapes:")[0]
	if len(e.steps) != 4 ||
		e.steps[0].kind != stepBid || e.steps[0].level != 1 ||
		e.steps[1].kind != stepAny ||
		e.steps[2].kind != stepBid || e.steps[2].level != 0 || e.steps[2].denom != 'Y' ||
		e.steps[3].kind != stepBid || !e.steps[3].negated || e.steps[3].denom != 'Z' {
		t.Errorf("step shapes wrong: %+v", e.steps)
	}
	if !e.anchored {
		t.Error("leading concrete step should anchor")
	}

	for _, bad := range []string{
		"1Q-2X = nope",
		"1X = text @notanumber",
		"1X; nonsense_atom = text",
		"...-X = TO PENALTY",
		"... = only wildcard",
		"1X = 5+X strong",
		"2C-2D-2N = rebid: p23+ balanced @0.5",
	} {
		if _, err := parseEntryLine(bad); err == nil {
			t.Errorf("parseEntryLine(%q) should fail", bad)
		}
	}
}

func mustID(t *testing.T, call string) uint8 {
	t.Helper()
	id, ok := vocabID(call)
	if !ok {
		t.Fatalf("bad call %q", call)
	}
	return id
}

// TestPatternMatchGoldens mirrors tests/test_patterns.py's matching cases;
// both sides must resolve identically.
func TestPatternMatchGoldens(t *testing.T) {
	rev := mustEntries(t, revLine)
	e, b := matchAt(t, rev, 0, []string{"1C", "P", "1H", "P"}, "2D")
	if e == nil || b['X'] != 0 || b['Y'] != 2 || b['Z'] != 1 {
		t.Fatalf("reverse should match with C<H bindings: %v %v", e, b)
	}
	// not a reverse: the new suit ranks below the opening
	if e, _ := matchAt(t, rev, 0, []string{"1H", "P", "1S", "P"}, "2D"); e != nil {
		t.Error("2D under 1H-1S is no reverse")
	}
	// opener's own-suit rebid
	if e, _ := matchAt(t, rev, 0, []string{"1C", "P", "1H", "P"}, "2C"); e != nil {
		t.Error("2C rebid matched the reverse")
	}
	// leading passes are skipped (3rd-seat opening)
	if e, _ := matchAt(t, rev, 0, []string{"P", "P", "1C", "P", "1H", "P"}, "2D"); e == nil {
		t.Error("reverse after two leading passes should match")
	}
	// opponents opened -> the anchored pattern must not fire
	if e, _ := matchAt(t, rev, 0, []string{"1H", "1S"}, "2C"); e != nil {
		t.Error("reverse matched with the opponents opening")
	}
	// dealer E: 1D(E)-P-1S(W)-P-2H(E) is a reverse for E-W (D < H)
	e, b = matchAt(t, rev, 1, []string{"1D", "P", "1S", "P"}, "2H")
	if e == nil || b['X'] != 1 || b['Y'] != 3 || b['Z'] != 2 {
		t.Fatalf("dealer-1 reverse wrong: %v %v", e, b)
	}

	// variables bind pairwise-distinct suits; a repeated letter binds the same
	two := mustEntries(t, "1X-1Y = two suits:")
	if e, _ := matchAt(t, two, 0, []string{"1C", "P"}, "1D"); e == nil {
		t.Error("1C then 1D should match 1X-1Y")
	}
	if e, _ := matchAt(t, two, 0, []string{"1C", "P"}, "1C"); e != nil {
		t.Error("X and Y bound the same suit")
	}
	raise := mustEntries(t, "1X-2X = raise:")
	if e, _ := matchAt(t, raise, 0, []string{"1S", "P"}, "2S"); e == nil {
		t.Error("same letter should bind the same suit")
	}
	if e, _ := matchAt(t, raise, 0, []string{"1S", "P"}, "2D"); e != nil {
		t.Error("same letter bound two suits")
	}
	// a variable MAY bind a literal suit of the pattern (XYZ over 1C needs
	// exactly that); an explicit != clause excludes instead
	xyz := mustEntries(t, "1X-1Y-1Z-2C = xyz relay:")
	if e, _ := matchAt(t, xyz, 0,
		[]string{"1C", "P", "1D", "P", "1H", "P"}, "2C"); e == nil {
		t.Error("XYZ over a 1C opening should match")
	}
	art := mustEntries(t, "1H-2X; X!=H = artificial:")
	if e, _ := matchAt(t, art, 0, []string{"1H", "P"}, "2D"); e == nil {
		t.Error("2D over 1H should match 1H-2X; X!=H")
	}
	if e, _ := matchAt(t, art, 0, []string{"1H", "P"}, "2H"); e != nil {
		t.Error("X!=H violated but matched")
	}

	// fully literal sequences
	s := mustEntries(t, "1H-2N-3S")
	if e, _ := matchAt(t, s, 0, []string{"1H", "P", "2N", "P"}, "3S"); e == nil {
		t.Error("literal sequence should match")
	}
	if e, _ := matchAt(t, s, 0, []string{"1H", "P", "2N", "P"}, "3D"); e != nil {
		t.Error("literal sequence matched the wrong call")
	}

	// own passes are not skipped implicitly
	if e, _ := matchAt(t, two, 0, []string{"1C", "P", "P", "1D"}, "1S"); e != nil {
		t.Error("own pass between the bids was skipped")
	}
	if e, _ := matchAt(t, two, 0, []string{"1C", "P"}, "1S"); e == nil {
		t.Error("opponent pass should be skipped implicitly")
	}

	// wildcard tail vs anchored
	tail := mustEntries(t, "...-2N = anywhere:")
	if e, _ := matchAt(t, tail, 0, []string{"1C", "P", "1D", "P", "1H", "P"}, "2N"); e == nil {
		t.Error("wildcard should match late in the auction")
	}
	open2n := mustEntries(t, "2N = opening:")
	if e, _ := matchAt(t, open2n, 0, []string{"1C", "P", "1D", "P", "1H", "P"}, "2N"); e != nil {
		t.Error("anchored 2N matched late in the auction")
	}
	if e, _ := matchAt(t, open2n, 0, []string{"P", "P"}, "2N"); e == nil {
		t.Error("anchored 2N should match the opening")
	}

	// parenthesized steps match opponent calls only
	comp := mustEntries(t, "1X-(1Y)-2Z; Z<Y = GF")
	if e, _ := matchAt(t, comp, 0, []string{"1C", "1S"}, "2D"); e == nil {
		t.Error("2D under 1C-(1S) should match (D<S)")
	}
	if e, _ := matchAt(t, comp, 0, []string{"1C", "P"}, "2D"); e != nil {
		t.Error("matched without the opponent overcall")
	}
	if e, _ := matchAt(t, comp, 0, []string{"1C", "1D"}, "2H"); e != nil {
		t.Error("Z<Y violated but matched")
	}

	// first match wins in file order
	a := mustEntries(t, "...-X = first:", "...-X = second:")
	if e, _ := matchAt(t, a, 0, []string{"1H"}, "X"); e == nil || e.text != "first" {
		t.Errorf("first-match-wins broken: %+v", e)
	}
}

func TestWildcardLevelNegationAndMidAny(t *testing.T) {
	// ?Y = a suit at any level
	e := mustEntries(t, "...-?Y = any level:")[0]
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "P"}, "3D"); got == nil {
		t.Error("?Y should match a 3-level suit")
	}
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "P"}, "3N"); got != nil {
		t.Error("?Y matched NT")
	}
	// !2D = any of our bids except 2D
	e = mustEntries(t, "1X-1Y-1Z-2C-!2D = relay break:")[0]
	pre := []string{"1C", "P", "1D", "P", "1H", "P", "2C", "P"}
	if got, _ := matchAt(t, []*patEntry{e}, 0, pre, "2H"); got == nil {
		t.Error("relay break should match 2H")
	}
	if got, _ := matchAt(t, []*patEntry{e}, 0, pre, "2D"); got != nil {
		t.Error("!2D matched 2D")
	}
	if got, _ := matchAt(t, []*patEntry{e}, 0, pre, "P"); got != nil {
		t.Error("!2D matched a pass")
	}
	// a mid-pattern "..." absorbs any run of calls; without it an
	// intervening bid breaks the pattern
	e = mustEntries(t, "1X-...-2X = raise later:")[0]
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "1D"}, "2C"); got == nil {
		t.Error("mid ... should absorb the intervening bid")
	}
	e = mustEntries(t, "1X-2X = raise directly:")[0]
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "1D"}, "2C"); got != nil {
		t.Error("intervening bid matched without ...")
	}
}

func TestCandidateAtoms(t *testing.T) {
	// jump: 1C-P-2D is a single "jump" (1D was available)
	e := mustEntries(t, "...-2Z; jump=1 = jump shift:")[0]
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "P"}, "2D"); got == nil {
		t.Error("jump=1 should match")
	}
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "P", "1D", "P"}, "2D"); got != nil {
		t.Error("jump=0 matched jump=1")
	}
	e = mustEntries(t, "...-2Z; jump=0 = cheapest:")[0]
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "P", "1D", "P"}, "2D"); got == nil {
		t.Error("jump=0 should match")
	}
	// below=4H
	e = mustEntries(t, "...-?Y; below=4H = below four hearts:")[0]
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1S", "P"}, "4D"); got == nil {
		t.Error("4D is below 4H")
	}
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1S", "P"}, "4S"); got != nil {
		t.Error("4S is not below 4H")
	}
	// level>=3
	e = mustEntries(t, "...-?Z; level>=3 = high:")[0]
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1H"}, "3C"); got == nil {
		t.Error("level 3 should match level>=3")
	}
	if got, _ := matchAt(t, []*patEntry{e}, 0, []string{"1H"}, "2C"); got != nil {
		t.Error("level 2 matched level>=3")
	}
}

func TestPatternDoubleConditions(t *testing.T) {
	dbls := mustEntries(t, penLine, toLine)
	kind := func(calls []string) string {
		e, _ := matchAt(t, dbls, 0, calls, "X")
		switch {
		case e == nil:
			return ""
		case e.flagPen:
			return "PENALTY"
		default:
			return "TO"
		}
	}
	if kind([]string{"1H"}) != "TO" {
		t.Error("plain double should be TO")
	}
	if kind([]string{"1H", "P", "P"}) != "TO" {
		t.Error("balancing double should still be TO")
	}
	if kind([]string{"P", "4S"}) != "PENALTY" {
		t.Error("double of their 4S should be PENALTY")
	}
	if kind([]string{"P", "4N"}) != "PENALTY" {
		t.Error("4N ranks above 4S")
	}
	if kind([]string{"P", "3S"}) != "TO" {
		t.Error("below 4S should stay TO")
	}
	if kind([]string{"1H", "X", "XX", "2D", "P", "P"}) != "PENALTY" {
		t.Error("our redouble should make it PENALTY")
	}
	if kind([]string{"1C", "1H", "X", "2D", "X", "2H"}) != "PENALTY" {
		t.Error("two prior doubles should make it PENALTY")
	}
	if kind([]string{"1C", "1H", "X", "2D", "P"}) != "TO" {
		t.Error("one prior double is not enough")
	}
	// file-defined GF: 1C-2D marked GF -> a later double is penalty
	all := mustEntries(t, "1X-2Y; Y>X = GF", penLine, toLine)
	e, _ := matchAt(t, all, 0, []string{"1C", "P", "2D", "2H", "3C", "3H"}, "X")
	if e == nil || !e.flagPen {
		t.Errorf("GF-conditioned PENALTY wrong: %+v", e)
	}
}

func TestPatternStateConditions(t *testing.T) {
	dbls := mustEntries(t, penLine, toLine)
	st := newMatchState(0)
	for i, id := range []int{int(mustID(t, "1H")), int(mustID(t, "P")), int(mustID(t, "P"))} {
		foldState(dbls, 0, st, i, id)
	}
	if st.passesSinceBid != 2 || st.activity[1] != 0 {
		t.Fatalf("state wrong: %+v", st)
	}
	bal := mustEntries(t, "...-1S; balancing = balance seat:")
	if e, _ := matchAt(t, bal, 0, []string{"1H", "P", "P"}, "1S"); e == nil {
		t.Error("balancing condition failed")
	}
	unc := mustEntries(t, "...-1S; uncontested = quiet:")
	if e, _ := matchAt(t, unc, 0, []string{"1H", "P", "P"}, "1S"); e != nil {
		t.Error("uncontested matched a contested auction")
	}
	if e, _ := matchAt(t, unc, 0, []string{"P", "P"}, "1S"); e == nil {
		t.Error("uncontested should match after passes")
	}
	passed := mustEntries(t, "...-1S; passed = we passed:")
	if e, _ := matchAt(t, passed, 0, []string{"P", "P", "1C", "P", "P"}, "1S"); e == nil {
		t.Error("passed-hand condition failed")
	}
	if e, _ := matchAt(t, passed, 0, []string{"1C", "P"}, "1S"); e != nil {
		t.Error("passed matched a hand that never called")
	}
	ourbid := mustEntries(t, "...-2D; our_bid>=1C = we opened:")
	if e, _ := matchAt(t, ourbid, 0, []string{"1C", "1H"}, "2D"); e == nil {
		t.Error("our_bid condition failed")
	}
	if e, _ := matchAt(t, ourbid, 0, []string{"1H"}, "2D"); e != nil {
		t.Error("our_bid matched when we never bid")
	}
}

func TestNewConditions(t *testing.T) {
	op := mustEntries(t, "...-1N; opener = rebid:")
	if e, _ := matchAt(t, op, 0, []string{"1C", "P", "1D", "P"}, "1N"); e == nil {
		t.Error("opener condition failed")
	}
	if e, _ := matchAt(t, op, 0, []string{"1C", "P"}, "1N"); e != nil {
		t.Error("opener matched a non-opener")
	}
	fourth := mustEntries(t, "...-2S; fourth = fourth suit:")
	if e, _ := matchAt(t, fourth, 0,
		[]string{"1C", "P", "1H", "P", "2D", "P"}, "2S"); e == nil {
		t.Error("fourth condition failed")
	}
	if e, _ := matchAt(t, fourth, 0, []string{"1C", "P", "1H", "P"}, "2S"); e != nil {
		t.Error("fourth matched with only two side suits")
	}
	noxyz := mustEntries(t, "...-2C; noxyz = not xyz:")
	if e, _ := matchAt(t, noxyz, 0,
		[]string{"1C", "P", "1D", "P", "1H", "P"}, "2C"); e != nil {
		t.Error("noxyz matched a live XYZ auction")
	}
	if e, _ := matchAt(t, noxyz, 0, []string{"1C", "1S", "1H", "P"}, "2C"); e == nil {
		t.Error("noxyz failed after interference")
	}
	ns := mustEntries(t, "...-2S; newsuit = new suit for hero:")
	if e, _ := matchAt(t, ns, 0, []string{"1C", "P"}, "2S"); e == nil {
		t.Error("newsuit failed")
	}
	if e, _ := matchAt(t, ns, 0, []string{"1S", "P", "1D", "P"}, "2S"); e != nil {
		t.Error("newsuit matched hero's own suit")
	}
	twoone := mustEntries(t, "1X-...-2Y; first, bids_by_them=0 = 2/1:")
	if e, _ := matchAt(t, twoone, 0, []string{"1C", "P"}, "2D"); e == nil {
		t.Error("2/1 should match")
	}
	if e, _ := matchAt(t, twoone, 0, []string{"1C", "X"}, "2D"); e == nil {
		t.Error("a double is not a bid: 2/1 should still match")
	}
	if e, _ := matchAt(t, twoone, 0, []string{"1C", "1H"}, "2D"); e != nil {
		t.Error("bids_by_them=0 violated but matched")
	}
}

func TestPatternRenderDesc(t *testing.T) {
	rev := mustEntries(t, revLine)
	e, b := matchAt(t, rev, 0, []string{"1C", "P", "1H", "P"}, "2D")
	if got := renderDesc(e, b); got != "5+ ♣ 4+ ♦ 16+ pts forcing" {
		t.Errorf("reverse render: %q", got)
	}
	e, b = matchAt(t, mustEntries(t, "1NT-2C = stayman ask: 4+H OR 4+S @! @1.0"),
		0, []string{"1N", "P"}, "2C")
	if got := renderDesc(e, b); got != "stayman ask 4+ ♥ or 4+ ♠" {
		t.Errorf("stayman render: %q", got)
	}
	e, _ = matchAt(t, mustEntries(t, "...-X = takeout: TO"), 0, []string{"1H"}, "X")
	if got := renderDesc(e, nil); got != "takeout takeout" {
		t.Errorf("TO render: %q", got)
	}
	e, b = matchAt(t, mustEntries(t, "2X = weak two: 6-7X p4-12"), 0, nil, "2S")
	if got := renderDesc(e, b); got != "weak two 6-7 ♠ 4-12 pts" {
		t.Errorf("weak two render: %q", got)
	}
}

func TestContextRefs(t *testing.T) {
	// T = our side's last suit
	e := mustEntries(t, "...-4N; we_bid = RKCB for {T}:")[0]
	ent, b := matchAt(t, []*patEntry{e}, 0, []string{"1S", "P", "2S", "P"}, "4N")
	if ent == nil || b['T'] != 3 {
		t.Fatalf("T binding wrong: %v %v", ent, b)
	}
	if got := renderDesc(e, b); got != "RKCB for ♠" {
		t.Errorf("T render: %q", got)
	}
	// L = the opponents' last suit
	e = mustEntries(t, "...-?Y; Y=L = cuebid of {L}:")[0]
	ent, b = matchAt(t, []*patEntry{e}, 0, []string{"1H"}, "2H")
	if ent == nil || b['L'] != 2 || b['Y'] != 2 {
		t.Fatalf("L binding wrong: %v %v", ent, b)
	}
	if got := renderDesc(e, b); got != "cuebid of ♥" {
		t.Errorf("L render: %q", got)
	}
	// P = partner's last suit
	e = mustEntries(t, "...-?Y; partnerbid, Y!=P = short {Y} fit {P}:")[0]
	ent, b = matchAt(t, []*patEntry{e}, 0, []string{"1S", "P"}, "4D")
	if ent == nil || b['P'] != 3 {
		t.Fatalf("P binding wrong: %v %v", ent, b)
	}
	if got := renderDesc(e, b); got != "short ♦ fit ♠" {
		t.Errorf("P render: %q", got)
	}
	// O = the other major of the candidate's major
	e = mustEntries(t, "1N-2C-2D-3X; X>=H = 4+X 5+O")[0]
	ent, b = matchAt(t, []*patEntry{e}, 0,
		[]string{"1N", "P", "2C", "P", "2D", "P"}, "3H")
	if ent == nil || b['O'] != 3 {
		t.Fatalf("O binding wrong: %v %v", ent, b)
	}
	if got := renderDesc(e, b); got != "4+ ♥ 5+ ♠" {
		t.Errorf("O render: %q", got)
	}
}

func TestPatternAlertForCall(t *testing.T) {
	spec, err := parseSystem("1N = p15-17 balanced\n\n1N = p10-12 balanced @1.0\n1H-2C =\n")
	if err != nil {
		t.Fatal(err)
	}
	if len(spec.entries) != 3 {
		t.Fatalf("want 3 entries, got %d", len(spec.entries))
	}
	// first match wins in file order
	alerts := spec.callAlerts(0, []string{"1N"}, 0)
	a, _ := alerts[0].(*bidAlert)
	if a == nil || a.Text != "15-17 pts balanced" {
		t.Fatalf("first match should win: %+v", alerts[0])
	}
	// an entry with an empty description suppresses the alert
	spec2, err := parseSystem("1N = p15-17 balanced\n1H-2C = @0")
	if err != nil {
		t.Fatal(err)
	}
	if got := spec2.callAlerts(0, []string{"1H", "P", "2C"}, 0); got != nil && got[2] != nil {
		t.Errorf("empty description should suppress: %+v", got[2])
	}
	// no match -> no alert
	spec3, _ := parseSystem("2X = weak two:")
	if got := spec3.callAlerts(0, []string{"1N"}, 0); got != nil {
		t.Errorf("uncovered call should have no alert: %+v", got)
	}
}

func TestPatternKVRouting(t *testing.T) {
	// bare-identifier lines stay key = value even when unknown to Go;
	// call tokens and pattern-shaped lines become entries
	spec, err := parseSystem("kr_tolerance = 0.5\nsome_future_key = 7\n\nP = a passed-hand note:\n2H = weak:")
	if err != nil {
		t.Fatal(err)
	}
	if len(spec.entries) != 2 {
		t.Fatalf("want 2 entries, got %d", len(spec.entries))
	}
	if _, err := parseSystem("kr_tolerance\n"); err == nil ||
		!strings.Contains(err.Error(), "expected key = value") {
		t.Errorf("missing = should fail as a kv line: %v", err)
	}
	if _, err := parseSystem("[general]\nkr_tolerance = 1.0\n"); err == nil ||
		!strings.Contains(err.Error(), "INI sections are gone") {
		t.Errorf("section headers should fail: %v", err)
	}
}

func TestPatternSlashAlternatives(t *testing.T) {
	// "/" separates alternative calls for ONE step: "(P/X/1D)" is their
	// pass, double or 1D
	e := mustEntries(t, "1X-(P/X/1D)-1Y = response: 4+Y @1.0")[0]
	alt := e.steps[1]
	if alt.kind != stepAlt || !alt.them || len(alt.alts) != 3 {
		t.Fatalf("alt step wrong: %+v", alt)
	}
	if alt.alts[0].kind != stepPass || alt.alts[1].kind != stepDbl ||
		alt.alts[2].kind != stepBid || alt.alts[2].level != 1 ||
		alt.alts[2].denom != 'D' {
		t.Errorf("alt members wrong: %+v", alt.alts)
	}
	if ent, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "P"}, "1H"); ent != e {
		t.Error("P alternative should match")
	}
	if ent, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "X"}, "1H"); ent != e {
		t.Error("X alternative should match")
	}
	if ent, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "1D"}, "1H"); ent != e {
		t.Error("1D alternative should match")
	}
	if ent, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "1S"}, "1H"); ent != nil {
		t.Error("1S must not match")
	}
	if ent, _ := matchAt(t, []*patEntry{e}, 0, []string{"1C", "XX"}, "1H"); ent != nil {
		t.Error("XX must not match")
	}

	// our-side alternatives: partner overcalled 1S or 2C, we bid 2D
	e2 := mustEntries(t, "(1X)-1S/2C-2D = cuebid raise: 4+D @1.0")[0]
	if e2.steps[1].them || e2.steps[1].kind != stepAlt {
		t.Fatalf("our alt step wrong: %+v", e2.steps[1])
	}
	// dealer E: (1H by W), 1S/2C by N, opponent pass, 2D by S
	if ent, _ := matchAt(t, []*patEntry{e2}, 1, []string{"1H", "1S", "P"}, "2D"); ent != e2 {
		t.Error("1S alternative should match")
	}
	if ent, _ := matchAt(t, []*patEntry{e2}, 1, []string{"1H", "2C", "P"}, "2D"); ent != e2 {
		t.Error("2C alternative should match")
	}
	if ent, _ := matchAt(t, []*patEntry{e2}, 1, []string{"1H", "2H", "P"}, "2D"); ent != nil {
		t.Error("2H must not match")
	}

	// suit variables bind through the alternative that matched
	e3 := mustEntries(t, "(1X/1Y)-2X = their-suit raise: 3+X @1.0")[0]
	ent, b := matchAt(t, []*patEntry{e3}, 1, []string{"1C"}, "2C")
	if ent != e3 || b['X'] != 0 {
		t.Errorf("X should bind to clubs: %v %v", ent, b)
	}
	if ent, _ := matchAt(t, []*patEntry{e3}, 1, []string{"1C"}, "2D"); ent != nil {
		t.Error("2D must not match X=clubs")
	}
	ent, b = matchAt(t, []*patEntry{e3}, 1, []string{"1D"}, "2D")
	if ent != e3 || b['X'] != 1 {
		t.Errorf("X should rebind to diamonds: %v %v", ent, b)
	}

	// a candidate step may itself be an alternative group
	e4 := mustEntries(t, "1X-1Y-2N/3N; opener = invitational: p10-12 @1.0")[0]
	if e4.steps[2].kind != stepAlt {
		t.Fatalf("last step should be alt: %+v", e4.steps[2])
	}
	if ent, _ := matchAt(t, []*patEntry{e4}, 0, []string{"1C", "P", "1H", "P"}, "2N"); ent != e4 {
		t.Error("2N alternative should match")
	}
	if ent, _ := matchAt(t, []*patEntry{e4}, 0, []string{"1C", "P", "1H", "P"}, "3N"); ent != e4 {
		t.Error("3N alternative should match")
	}
	if ent, _ := matchAt(t, []*patEntry{e4}, 0, []string{"1C", "P", "1H", "P"}, "2D"); ent != nil {
		t.Error("2D must not match")
	}

	for _, bad := range []string{
		"1X-(P/...)-1Y = x:",
		"1X-(P/(1D))-1Y = x:",
		"1X-/1Y = x:",
	} {
		if _, err := parseEntryLine(bad); err == nil {
			t.Errorf("parseEntryLine(%q) should fail", bad)
		}
	}
}

func TestPatternDescStrictRules(t *testing.T) {
	// "HUMAN TEXT: RULES" -- text before the first ":" is free alert text,
	// everything after it must parse as rule tokens
	e := mustEntries(t, "1X-1Y-2Z; X<Z = reverse: 5+X 4+Z p>16 F @2.0")[0]
	if e.text != "reverse" || e.rules != "5+X 4+Z p>16 F @2.0" ||
		e.desc != "reverse: 5+X 4+Z p>16 F @2.0" {
		t.Errorf("split wrong: %+v", e)
	}
	if !e.flagF {
		t.Error("flags must come from the rules section")
	}
	// no colon: the whole description is rules
	e = mustEntries(t, "1N = p15-17 balanced")[0]
	if e.text != "" || e.rules != "p15-17 balanced" {
		t.Errorf("rules-only split wrong: %+v", e)
	}
	// text-only descriptions end with the colon; attrs stay line-level
	e = mustEntries(t, "...-6X = small slam to play: @0")[0]
	if e.text != "small slam to play" || e.weight != 0.0 {
		t.Errorf("text-only split wrong: %+v", e)
	}
	// free text where rules belong is a hard error, not inert text
	for _, bad := range []string{
		"2X = 5-7X weak two strong @0.5",
		"2C-2D-2N = strong 2C rebid: p23+ balanced @0.5",
		"1N-2C-2D-3H = smolen: 4+H and 5+S GF @!",
	} {
		_, err := parseEntryLine(bad)
		if err == nil || !strings.Contains(err.Error(), "invalid rule token") {
			t.Errorf("parseEntryLine(%q) should fail on invalid rules: %v", bad, err)
		}
	}
}

func TestPatternBidcmpOperators(t *testing.T) {
	// their_bid/our_bid accept >=, <=, >, <, = against the side's highest bid
	// (0 when silent). dealer N; N passes, E (them) bids, S (us) is candidate.
	le := mustEntries(t, "...-2N; their_bid<=2H = low: p>10")
	ge := mustEntries(t, "...-2N; their_bid>=2S = high: p>10")
	if e, _ := matchAt(t, le, 0, []string{"P", "1S"}, "2N"); e == nil {
		t.Error("1S should satisfy their_bid<=2H")
	}
	if e, _ := matchAt(t, le, 0, []string{"P", "2H"}, "2N"); e == nil {
		t.Error("2H (boundary) should satisfy their_bid<=2H")
	}
	if e, _ := matchAt(t, le, 0, []string{"P", "2S"}, "2N"); e != nil {
		t.Error("2S must not satisfy their_bid<=2H")
	}
	if e, _ := matchAt(t, ge, 0, []string{"P", "2S"}, "2N"); e == nil {
		t.Error("2S (boundary) should satisfy their_bid>=2S")
	}
	if e, _ := matchAt(t, ge, 0, []string{"P", "1S"}, "2N"); e != nil {
		t.Error("1S must not satisfy their_bid>=2S")
	}

	// strict > and <
	gt := mustEntries(t, "...-2N; their_bid>2H = over: p>10")
	lt := mustEntries(t, "...-2N; their_bid<2H = under: p>10")
	if e, _ := matchAt(t, gt, 0, []string{"P", "2S"}, "2N"); e == nil {
		t.Error("2S should satisfy their_bid>2H")
	}
	if e, _ := matchAt(t, gt, 0, []string{"P", "2H"}, "2N"); e != nil {
		t.Error("2H must not satisfy their_bid>2H")
	}
	if e, _ := matchAt(t, lt, 0, []string{"P", "1S"}, "2N"); e == nil {
		t.Error("1S should satisfy their_bid<2H")
	}
	if e, _ := matchAt(t, lt, 0, []string{"P", "2H"}, "2N"); e != nil {
		t.Error("2H must not satisfy their_bid<2H")
	}

	// exact "="
	eq := mustEntries(t, "...-2N; their_bid=1S = exact: p>10")
	if e, _ := matchAt(t, eq, 0, []string{"P", "1S"}, "2N"); e == nil {
		t.Error("1S should satisfy their_bid=1S")
	}
	if e, _ := matchAt(t, eq, 0, []string{"P", "2S"}, "2N"); e != nil {
		t.Error("2S must not satisfy their_bid=1S")
	}

	// silent opponents: high is 0 -> <=X true, >=X false
	if e, _ := matchAt(t, le, 0, []string{"P", "P"}, "2N"); e == nil {
		t.Error("silent opponents should satisfy their_bid<=2H")
	}
	if e, _ := matchAt(t, ge, 0, []string{"P", "P"}, "2N"); e != nil {
		t.Error("silent opponents must not satisfy their_bid>=2S")
	}

	// below= stays candidate-relative and "=" only
	for _, bad := range []string{
		"...-?Y; below<=4H = cheap: p>10",
		"...-2N; their_bid~2H = bogus: p>10",
	} {
		if _, err := parseEntryLine(bad); err == nil {
			t.Errorf("parseEntryLine(%q) should fail", bad)
		}
	}
}
