package clap

import (
	"math"
	"math/rand/v2"
	"testing"
)

// room is a block of a quiet room, and loud one of a clap or a voice at amplitude a.
func room(r *rand.Rand) []int16 {
	b := make([]int16, block)
	for i := range b {
		b[i] = int16(r.IntN(121) - 60)
	}
	return b
}

// thud is a block of a low sound at amplitude a: a knock, a footstep, a cup set down.
func thud(n, a int) []int16 {
	b := make([]int16, block)
	for i := range b {
		b[i] = int16(float64(a) * math.Sin(2*math.Pi*150*float64(n*block+i)/16000))
	}
	return b
}

// struck is a block of a hard thing struck, ringing at 2 kHz: bright enough for Normal, not for Strict.
func struck(n, a int) []int16 {
	b := make([]int16, block)
	for i := range b {
		b[i] = int16(float64(a) * math.Sin(2*math.Pi*2000*float64(n*block+i)/16000))
	}
	return b
}

// ping is a tonal resonant ceramic/glass/metal clink at f1+f2 Hz: bright enough (~1.1) to pass a pure
// brightness threshold, but spectrally narrow (low SFM).
func ping(n, a int, f1, f2 float64) []int16 {
	b := make([]int16, block)
	for i := range b {
		t := float64(n*block+i) / 16000.0
		v := 0.5*math.Sin(2*math.Pi*f1*t) + 0.5*math.Sin(2*math.Pi*f2*t)
		b[i] = int16(float64(a) * v)
	}
	return b
}

// highClink is an ultra-high-frequency metallic/cutlery clink (high-passed white noise -> bright ~1.8).
func highClink(r *rand.Rand, a int) []int16 {
	b := make([]int16, block)
	prev := 0.0
	for i := range b {
		x := float64(r.IntN(2*a+1) - a)
		hp := 0.5 * (x - prev)
		prev = x
		if hp > 32767 {
			hp = 32767
		} else if hp < -32768 {
			hp = -32768
		}
		b[i] = int16(hp)
	}
	return b
}

// warmClap is lower-brightness broadband noise (1-pole low-pass -> bright ~0.95, still flat broadband).
func warmClap(r *rand.Rand, a int) []int16 {
	b := make([]int16, block)
	y := 0.0
	for i := range b {
		x := float64(r.IntN(2*a+1) - a)
		y = 0.55*y + 0.45*x
		b[i] = int16(y)
	}
	return b
}

func loud(r *rand.Rand, a int) []int16 {
	b := make([]int16, block)
	for i := range b {
		b[i] = int16(r.IntN(2*a+1) - a)
	}
	return b
}

// run plays a script to a detector after a second of the room: "." a block of room, "x" a block of clap
// loud, "q" a quieter clap, "b" a bounce a little quieter than "x", "k" a knock, "t" a hard desk struck,
// "r" a block rising (a voice starting), and answers how many double claps it heard, with Normal's limits.
func run(script string) int { n, _ := runWith(normal, script); return n }

// runWith is run with the limits given, and answers the detector too, for what it heard.
func runWith(l limits, script string) (int, *detector) {
	r := rand.New(rand.NewPCG(7, 8))
	d := newDetector(l)
	for range 100 {
		d.add(room(r))
	}
	n := 0
	for i, c := range script {
		b := room(r)
		switch c {
		case 'x':
			b = loud(r, 6000)
		case 'q':
			b = loud(r, 1200)
		case 'b':
			b = loud(r, 4000)
		case 't':
			b = struck(i, 6000)
		case 'k':
			b = thud(i, 8000)
		case 'r':
			b = loud(r, 250)
		case 'w':
			b = warmClap(r, 11000)
		case 'h':
			b = highClink(r, 9000)
		case 'p':
			b = ping(i, 6000, 2600, 3400)
		}
		if d.add(b) {
			n++
		}
	}
	return n, d
}

func repeat(s string, n int) string {
	out := ""
	for range n {
		out += s
	}
	return out
}

func TestADoubleClapIsHeard(t *testing.T) {
	gap := repeat(".", 30)
	if n := run("xx" + gap + "xx" + repeat(".", 60)); n != 1 {
		t.Errorf("a double clap heard %d times", n)
	}
}

func TestWhatIsNotADoubleClap(t *testing.T) {
	for name, script := range map[string]string{
		"one clap":          "xx" + repeat(".", 120),
		"three claps":       "xx" + repeat(".", 30) + "xx" + repeat(".", 20) + "xx" + repeat(".", 80),
		"too close":         "xx" + repeat(".", 5) + "xx" + repeat(".", 80),
		"too far apart":     "xx" + repeat(".", 100) + "xx" + repeat(".", 80),
		"somebody talking":  repeat("x", 50) + repeat(".", 30) + repeat("x", 50) + repeat(".", 80),
		"applause":          repeat("xx"+repeat(".", 12), 12) + repeat(".", 80),
		"a knock, twice":    "kk" + repeat(".", 30) + "kk" + repeat(".", 80),
		"a loud and a soft": "xx" + repeat(".", 30) + "qq" + repeat(".", 80),
		"no sharp start":    "rxx" + repeat(".", 30) + "rxx" + repeat(".", 80),
	} {
		if n := run(script); n != 0 {
			t.Errorf("%s heard as %d double claps", name, n)
		}
	}
}

// After a reset, what came before is not half of a double clap.
func TestResetForgetsTheFirstClap(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 1))
	d := newDetector(normal)
	for range 100 {
		d.add(room(r))
	}
	for _, c := range "xx" + repeat(".", 30) {
		b := room(r)
		if c == 'x' {
			b = loud(r, 6000)
		}
		d.add(b)
	}
	d.reset()
	heard := false
	for _, c := range "xx" + repeat(".", 60) {
		b := room(r)
		if c == 'x' {
			b = loud(r, 6000)
		}
		heard = heard || d.add(b)
	}
	if heard {
		t.Error("a clap before a reset made a double clap with one after")
	}
}

// Strict still hears two real claps, and leaves out the two things #373 found passing in a room with a hard
// desk: a hit and its quieter bounce, and a sound bright enough for Normal but not as bright as hands.
func TestStrictLeavesOutADeskButNotAClap(t *testing.T) {
	gap := repeat(".", 30)
	if n, _ := runWith(strict, "xx"+gap+"xx"+repeat(".", 60)); n != 1 {
		t.Errorf("Strict heard a double clap %d times", n)
	}
	for name, script := range map[string]string{
		"a hit and its bounce": "xx" + gap + "bb" + repeat(".", 60),
		"a hard desk, twice":   "tt" + gap + "tt" + repeat(".", 60),
	} {
		if n := run(script); n != 1 {
			t.Errorf("%s: Normal heard %d, want 1 (else this test is not testing Strict)", name, n)
		}
		if n, _ := runWith(strict, script); n != 0 {
			t.Errorf("%s: Strict heard %d double claps", name, n)
		}
	}
}

// What the two claps measured goes with the event: how loud, how bright, SFM, and how far apart.
func TestADoubleClapKeepsWhatItMeasured(t *testing.T) {
	_, d := runWith(normal, "xx"+repeat(".", 30)+"xx"+repeat(".", 60))
	p := d.heard
	if p.first.peak < 30 || p.second.peak < 30 {
		t.Errorf("peaks %.1f and %.1f dB over the room, want a clap's", p.first.peak, p.second.peak)
	}
	if p.first.bright < 1 || p.second.bright < 1 {
		t.Errorf("brightness %.2f and %.2f, want white noise's (about 1.4)", p.first.bright, p.second.bright)
	}
	if p.first.sfm < 0.3 || p.second.sfm < 0.3 {
		t.Errorf("sfm %.2f and %.2f, want broadband noise's (>=0.3)", p.first.sfm, p.second.sfm)
	}
	if p.apart < twoApartMin || p.apart > twoApartMax {
		t.Errorf("%d blocks apart, want %d to %d", p.apart, twoApartMin, twoApartMax)
	}
}

// TestReverberantKitchenDoubleClap simulates a hard-surfaced kitchen (RT60 ~0.6 s) where a loud
// +53 dB clap leaves a reverb tail still +15-25 dB over the room floor when the second clap lands
// 200-400 ms later. Stock onsetFrom (<6 dB) rejected all of these; reverbJump must hear them while
// still rejecting three claps in the same reverb.
func TestReverberantKitchenDoubleClap(t *testing.T) {
	for _, tc := range []struct {
		name string
		lim  limits
	}{
		{"normal", normal},
		{"strict", strict},
	} {
		runWithLim := func(gaps []int, rt60Blocks float64) int {
			r := rand.New(rand.NewPCG(42, 99))
			d := newDetector(tc.lim)
			for range 100 {
				d.add(room(r))
			}
			clapStarts := []int{0}
			pos := 0
			for _, g := range gaps {
				pos += g
				clapStarts = append(clapStarts, pos)
			}
			total := pos + 100
			heard := 0
			env := 0.0
			decay := math.Pow(10, -3.0/rt60Blocks)
			clapIdx := 0
			for blk := range total {
				env *= decay
				if clapIdx < len(clapStarts) && blk == clapStarts[clapIdx] {
					env = 25000.0
					clapIdx++
				}
				b := room(r)
				if env > 1.0 {
					a := min(int(env), 30000)
					tail := loud(r, a)
					for i := range b {
						v := int(b[i]) + int(tail[i])
						if v > 32767 {
							v = 32767
						} else if v < -32768 {
							v = -32768
						}
						b[i] = int16(v)
					}
				}
				if d.add(b) {
					heard++
				}
			}
			return heard
		}
		for _, gap := range []int{18, 25, 35, 50, 75} {
			if n := runWithLim([]int{gap}, 60.0); n != 1 {
				t.Errorf("%s reverberant double clap at %dms apart: heard %d, want 1", tc.name, gap*10, n)
			}
		}
		if n := runWithLim([]int{25, 25}, 60.0); n != 0 {
			t.Errorf("%s reverberant triple clap (250ms, 250ms): heard %d, want 0", tc.name, n)
		}
		if n := runWithLim([]int{25, 25, 25}, 60.0); n != 0 {
			t.Errorf("%s reverberant four-clap applause: heard %d, want 0", tc.name, n)
		}
	}
}

// Continuous applause or kitchen clatter must not trigger a double clap on its final two hits
// (even across a 600ms pause in clatter, as seen at 2026-12-10 07:11), while a deliberate double clap
// after a full 1.5s quiet cooldown (or after one isolated unlike sound) still fires.
func TestClatterTailDoesNotTrigger(t *testing.T) {
	for name, script := range map[string]string{
		"four claps":              repeat("xx"+repeat(".", 25), 4) + repeat(".", 80),
		"six claps applause":      repeat("xx"+repeat(".", 25), 6) + repeat(".", 80),
		"rapid bounce then clap":  "xx" + repeat(".", 8) + "xx" + repeat(".", 22) + "xx" + repeat(".", 80),
		"long sound then clatter": repeat("x", 25) + repeat(".", 15) + "xx" + repeat(".", 25) + "xx" + repeat(".", 80),
	} {
		for _, lim := range []limits{normal, strict} {
			if n, _ := runWith(lim, script); n != 0 {
				t.Errorf("%s heard %d double claps, want 0", name, n)
			}
		}
	}
	// Strict (kitchen) holds a 1.5s clatter cooldown across a 600ms pause in clatter (2026-12-10 07:11).
	kitchenPause := repeat("xx"+repeat(".", 25), 4) + repeat(".", 60) + "xx" + repeat(".", 45) + "xx" + repeat(".", 80)
	if n, _ := runWith(strict, kitchenPause); n != 0 {
		t.Errorf("strict clatter + 600ms + 2 hits heard %d double claps, want 0", n)
	}
	// After clatter stops and 1.6s of quiet passes, a deliberate double clap still fires on Strict.
	afterQuiet := repeat("xx"+repeat(".", 25), 4) + repeat(".", 160) + "xx" + repeat(".", 25) + "xx" + repeat(".", 60)
	if n, _ := runWith(strict, afterQuiet); n != 1 {
		t.Errorf("double clap after clatter + 1.6s quiet heard %d, want 1", n)
	}
	// A single quieter sound followed 300ms later by a loud deliberate double clap still fires.
	afterUnlike := "qq" + repeat(".", 30) + "xx" + repeat(".", 25) + "xx" + repeat(".", 60)
	if n, _ := runWith(normal, afterUnlike); n != 1 {
		t.Errorf("double clap after unlike noise heard %d, want 1", n)
	}
}

// Chained dissimilar kitchen impacts (3+ unlike sounds in rapid succession) enter 1.5s clatter cooldown
// in Strict mode so a coincidental matching pair right afterward does not false-trigger.
func TestChainedUnlikeClatterEntersCooldown(t *testing.T) {
	// 3 unlike hits: q (soft), x (loud), q (soft) -> 2 consecutive unlikes -> enters 1.5s cooldown;
	// trailing matching xx..xx 500ms later must be suppressed in Strict.
	script := "qq" + repeat(".", 25) + "xx" + repeat(".", 25) + "qq" + repeat(".", 50) + "xx" + repeat(".", 25) + "xx" + repeat(".", 60)
	if n, _ := runWith(strict, script); n != 0 {
		t.Errorf("strict chained unlike clatter heard %d double claps, want 0", n)
	}
}

// Dry bedroom claps on Normal (e.g., white-trash 2026-12-10 20:01) naturally vary 6.5-9.0 dB across
// 1-2 block direct-path peaks, and a human retry ~1 s after dissimilar impacts must never be trapped
// in a self-refreshing 1.5 s clatter cooldown.
func TestNormalDryBedroomVarianceAndRetry(t *testing.T) {
	r := rand.New(rand.NewPCG(55, 66))
	// +8.5 dB difference (amp 6000 vs 16000, ~2.67x): must fire on Normal, rejected on Strict.
	runPair := func(lim limits, a1, a2, gap int) int {
		d := newDetector(lim)
		for range 100 {
			d.add(room(r))
		}
		heard := 0
		for range 2 {
			if d.add(loud(r, a1)) {
				heard++
			}
		}
		for range gap {
			if d.add(room(r)) {
				heard++
			}
		}
		for range 1 {
			if d.add(loud(r, a2)) {
				heard++
			}
		}
		for range 60 {
			if d.add(room(r)) {
				heard++
			}
		}
		return heard
	}
	if n := runPair(normal, 6000, 16000, 51); n != 1 {
		t.Errorf("normal +8.5 dB bedroom double clap: heard %d, want 1", n)
	}
	if n := runPair(normal, 16000, 6000, 79); n != 1 {
		t.Errorf("normal -8.5 dB bedroom double clap: heard %d, want 1", n)
	}
	if n := runPair(strict, 6000, 16000, 51); n != 0 {
		t.Errorf("strict +8.5 dB pair: heard %d, want 0", n)
	}
	// Retry ~1.0s after 3 unlike hits (>10 dB apart) must NOT be swallowed by a 1.5s cooldown on Normal.
	retryScript := "qq" + repeat(".", 50) + "xx" + repeat(".", 50) + "qq" + repeat(".", 100) + "xx" + repeat(".", 45) + "xx" + repeat(".", 60)
	if n, _ := runWith(normal, retryScript); n != 1 {
		t.Errorf("normal retry 1.0s after unlike hits: heard %d, want 1", n)
	}
}

// Strict rejects kitchen-specific false positives that share peak/timing with claps:
// ultra-high-frequency metallic/cutlery clinks, tonal resonant dish/glass pings, mismatched brightness pairs,
// and overly long 150ms bangs.
func TestStrictRejectsKitchenNonClaps(t *testing.T) {
	gap := repeat(".", 30)
	for name, script := range map[string]string{
		"high-freq cutlery clink (bright > 1.65)": "hh" + gap + "hh" + repeat(".", 60),
		"tonal resonant dish ping (low SFM)":      "pp" + gap + "pp" + repeat(".", 60),
		"mismatched brightness (warm vs white)":   "ww" + gap + "xx" + repeat(".", 60),
		"long 150ms bang":                         repeat("x", 15) + gap + repeat("x", 15) + repeat(".", 60),
	} {
		if n, _ := runWith(strict, script); n != 0 {
			t.Errorf("Strict %s: heard %d double claps, want 0", name, n)
		}
	}
	// Verify two matching warm broadband claps still pass Strict (no over-rejection of real claps).
	if n, _ := runWith(strict, "ww"+gap+"ww"+repeat(".", 60)); n != 1 {
		t.Errorf("Strict two matching warm broadband claps: heard %d, want 1", n)
	}
}

// Walking into a quiet bedroom can briefly elevate d.floor before clap 1; freezing d.floor in both
// directions while waiting for clap 2 keeps physically identical claps from diverging by 6-9 dB
// and failing alike() as "unlike".
func TestElevatedPreClapFloorDoesNotCauseUnlike(t *testing.T) {
	for _, tc := range []struct {
		name string
		lim  limits
	}{
		{"normal", normal},
		{"strict", strict},
	} {
		for _, gap := range []int{24, 62} {
			r := rand.New(rand.NewPCG(11, 22))
			d := newDetector(tc.lim)
			// Establish elevated pre-clap room level (e.g., footsteps/rustle), floor ~12-15 RMS.
			for range 200 {
				d.add(loud(r, 25))
			}
			floorBefore := d.floor
			if floorBefore < 10 {
				t.Fatalf("expected elevated pre-clap floor >= 10, got %.2f", floorBefore)
			}
			// Clap 1, quiet gap (RMS ~4, well below floorBefore), Clap 2, trailing quiet.
			heard := 0
			quietBlock := func() []int16 { return loud(r, 6) }
			clapBlock := func() []int16 { return loud(r, 3000) }
			for range 2 {
				if d.add(clapBlock()) {
					heard++
				}
			}
			for range gap {
				if d.add(quietBlock()) {
					heard++
				}
			}
			for range 2 {
				if d.add(clapBlock()) {
					heard++
				}
			}
			for range 60 {
				if d.add(quietBlock()) {
					heard++
				}
			}
			if heard != 1 {
				t.Errorf("%s elevated-floor double clap (%dms gap): heard %d, want 1", tc.name, gap*10, heard)
			}
			if diff := math.Abs(d.heard.first.peak - d.heard.second.peak); diff > 2.0 {
				t.Errorf("%s elevated-floor peak drift %.1f dB (first=%.1f second=%.1f), want <= 2.0 dB",
					tc.name, diff, d.heard.first.peak, d.heard.second.peak)
			}
			// After the double clap completes, floor must resume tracking down to the quiet room.
			if d.floor >= floorBefore*0.6 {
				t.Errorf("%s floor did not resume decaying after clap finished: before=%.2f after=%.2f",
					tc.name, floorBefore, d.floor)
			}
		}
	}
}

// A short bedroom clap that starts in the last 1-4 ms of a 10 ms block lifts that block above
// onsetFrom (+6 dB) without crossing d.over (+24 dB). Checking the previous block's quiet first
// half catches the main peak on the next block while still rejecting full-block rising starts.
func TestBoundarySplitClapOnset(t *testing.T) {
	makeSplitBlock := func(r *rand.Rand, quietSamples, edgeAmp int) []int16 {
		b := room(r)
		edge := loud(r, edgeAmp)
		for i := quietSamples; i < block; i++ {
			b[i] = edge[i]
		}
		return b
	}

	for _, tc := range []struct {
		name string
		lim  limits
	}{
		{"normal", normal},
		{"strict", strict},
	} {
		for _, mode := range []string{"clap1_split", "clap2_split", "both_split"} {
			for _, quietSamples := range []int{100, 120, 140, 152} {
				r := rand.New(rand.NewPCG(33, 44))
				d := newDetector(tc.lim)
				for range 100 {
					d.add(room(r))
				}
				heard := 0
				send := func(b []int16) {
					if d.add(b) {
						heard++
					}
				}
				// Edge amplitude 800 over 8-60 samples lifts whole block ~10-20 dB (< Strict 24 dB)
				// while leaving the first half (0..79) at quiet room level.
				if mode == "clap1_split" || mode == "both_split" {
					send(makeSplitBlock(r, quietSamples, 800))
				}
				send(loud(r, 6000))
				send(loud(r, 6000))
				for range 30 {
					send(room(r))
				}
				if mode == "clap2_split" || mode == "both_split" {
					send(makeSplitBlock(r, quietSamples, 800))
				}
				send(loud(r, 6000))
				send(loud(r, 6000))
				for range 60 {
					send(room(r))
				}
				if heard != 1 {
					t.Errorf("%s %s (quietSamples=%d): heard %d, want 1", tc.name, mode, quietSamples, heard)
				}
			}
		}
	}
}
