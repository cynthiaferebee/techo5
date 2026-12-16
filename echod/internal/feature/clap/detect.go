package clap

import (
	"math"

	"github.com/HuskerMinion/techo5/echod/internal/lib/fft"
)

// The detector: two claps, a beat apart and alike, and then quiet.
//
// A clap is a sharp, short, bright, broadband sound. Sharp: it starts in one block from about the room's own
// level to far over it, where speech, music and a door closing rise over several. Short: it is down again,
// well under its own peak, within a few blocks. Bright and broadband: its energy reaches high up across a
// flat noise-like spectrum, as a slap of two hands does, where a knock on a door, a footstep, a dog's bark
// or a cup set down are mostly low, and a ceramic/glass/metal clink rings at narrow tonal or ultra-high
// frequencies. Two of them, as alike in loudness, length and brightness as two claps by one person are, a
// beat apart, and nothing after.
//
// The room's level is followed the way the leveler follows it (hardware/mic/level.go): down quickly, up
// slowly, so a clap does not raise it and a room that gets louder for a while is heard as louder.

const (
	// block is how much audio one look takes, in samples at 16 kHz: 10 ms.
	block = 160

	// fftSize is the zero-padded FFT size for onset spectral flatness: 256 samples -> 62.5 Hz/bin at 16 kHz.
	fftSize = 256
	// sfmBinLo and sfmBinHi bound the 500 Hz - 6000 Hz band used for spectral flatness.
	sfmBinLo = 8
	sfmBinHi = 96

	// onsetFrom is how far over the room the block before a clap's start may be at most, in dB: a clap
	// starts from about the room.
	onsetFrom = 6.0

	// reverbJump is how far a second (or subsequent) clap must jump above the previous block in a single
	// 10 ms step when clap 1's reverb tail has not yet decayed below onsetFrom.
	reverbJump = 12.0

	// clapDrop is how far under its own peak a clap has to fall within maxBlocks for it to have been short.
	clapDrop = 12.0

	// twoApart is the gap between the ends of the two claps, in blocks: 150 to 850 ms, a deliberate double
	// clap and not one clap's echo or a round of applause.
	twoApartMin = 15
	twoApartMax = 85

	// quietAfter is how long after the second clap nothing else clap-like may come, in blocks: 450 ms,
	// so applause and kitchen clatter bursts are not taken for two claps.
	quietAfter = 45

	// clatterCooldown is how long the room must stay free of clap-like impacts after applause, rapid
	// bounces, long bangs, or chained unlike impacts before a new double clap may start: 1.5 s.
	clatterCooldown = 150

	// floorDown and floorUp are how much of the way to a block's level the room's level moves.
	floorDown = 0.3
	floorUp   = 0.002

	// leastFloor is as quiet as the room's level is taken to be, as a block's RMS: below it, the numbers
	// are the converter's own noise.
	leastFloor = 4.0
)

var (
	clapFFT  = fft.New(fftSize)
	clapHann [block]float32
)

func init() {
	for i := range clapHann {
		clapHann[i] = float32(0.5 * (1 - math.Cos(2*math.Pi*float64(i)/float64(block-1))))
	}
}

// limits are what it takes to be a double clap, the ones Normal and Strict choose between.
type limits struct {
	// over is how far over the room a block has to be to be a clap's start, in dB.
	over float64

	// bright is the least ratio of the first difference's RMS to the block's RMS for the sound to be a
	// clap's rather than a knock's: about 1.4 for white noise, 0.77 for 2 kHz, 0.2 for 400 Hz.
	// maxBright, when > 0, rejects ultra-high-frequency metallic/ceramic clinks (>4-6 kHz).
	bright    float64
	maxBright float64

	// minSFM, when > 0, is the minimum spectral flatness (Wiener entropy in 500-6000 Hz) at onset:
	// broadband hand claps are ~0.35-0.65, whereas resonant dish/glass/metal pings and piano notes are <0.08.
	minSFM float64

	// alikeDB is how far apart the two claps' peaks may be (dB), alikeBlocks their lengths (blocks),
	// and alikeBright (when > 0) their onset brightnesses.
	alikeDB     float64
	alikeBlocks int
	alikeBright float64

	// maxBlocks is the maximum clap duration in 10 ms blocks before it is rejected as too_long.
	maxBlocks int

	// cooldownBlocks is how many quiet blocks must follow applause, rapid bounces, long bangs, or
	// (when clatterUnlike is set) chained unlike impacts before a new double clap may start.
	// Defaults to quietAfter (450 ms) when <= 0.
	cooldownBlocks int
	clatterUnlike  bool
}

// normal is the default (bedroom / dry rooms): allows natural 6-9 dB direct-path clap variance and uses
// a short quietAfter (450 ms) cooldown without chained-unlike lockouts so retries never stall.
// strict is for reverberant kitchens and hard desks (#373): louder over the room, broadband (bounded
// brightness + spectral flatness), shorter max duration, 1.5 s clatter cooldown (including chained
// unlike impacts), and the two claps closely matched in peak, duration, and brightness.
var (
	normal = limits{over: 18, bright: 0.5, alikeDB: 10, alikeBlocks: 6, maxBlocks: 20, cooldownBlocks: quietAfter}
	strict = limits{over: 24, bright: 0.78, maxBright: 1.65, minSFM: 0.12, alikeDB: 3, alikeBlocks: 2, alikeBright: 0.30, maxBlocks: 13, cooldownBlocks: clatterCooldown, clatterUnlike: true}
)

// clap is one heard: peak over the room, length in blocks, onset brightness, and onset spectral flatness.
type clap struct {
	peak   float64
	blocks int
	bright float64
	sfm    float64
	prob   float64
}

// pair is the double clap last heard, for the event: the two claps and the blocks between their ends.
type pair struct {
	first, second clap
	apart         int
}

// detector looks at the microphone a block at a time.
type detector struct {
	limits

	floor        float64 // the room's level, as RMS
	prevOver     float64 // how far over the room the block before was, in dB
	prevHeadOver float64 // how far over the room the first half of the block before was, in dB
	blocks       int

	// The clap being heard: blocks since it started (-1 for none), peak, onset brightness and SFM.
	inClap      int
	peak        float64
	onsetBright float64
	onsetSFM    float64

	// The claps so far: the first, blocks since it ended, how many, quiet blocks, clatter tracking.
	first        clap
	sinceFirst   int
	claps        int
	quiet        int
	cooldown     int // quiet blocks required before a new double clap may start (after clatter/applause)
	unlikeStreak int // consecutive unlike impacts inside the pair window (clatter detection)

	fftBuf [fftSize]complex64

	// heard is the double clap add last answered true for.
	heard pair
	next  pair

	// trace, when set, logs clap candidate and rejection reasons for diagnostics.
	trace func(kind string, db, prevDB, bright, sfm float64, blocks, apartMS int)
}

func newDetector(l limits) *detector { return &detector{limits: l, floor: leastFloor, inClap: -1} }

func (d *detector) cooldownLen() int {
	if d.cooldownBlocks > 0 {
		return d.cooldownBlocks
	}
	return quietAfter
}

// measure is a block's RMS, how bright it is, and the RMS of its first half (with each mean taken out
// separately so a loud spike in the second half cannot skew the first half's baseline).
func measure(b []int16) (rms, brightness, headRMS float64) {
	half := len(b) / 2
	var mean, headMean float64
	for i, v := range b {
		x := float64(v)
		mean += x
		if i < half {
			headMean += x
		}
	}
	mean /= float64(len(b))
	if half > 0 {
		headMean /= float64(half)
	}
	var sum, headSum, diff float64
	prev := float64(b[0])
	for i, v := range b {
		x := float64(v)
		sum += (x - mean) * (x - mean)
		if i < half {
			headSum += (x - headMean) * (x - headMean)
		}
		d := x - prev
		diff += d * d
		prev = x
	}
	n := float64(len(b))
	rms = math.Sqrt(sum / n)
	if half > 0 {
		headRMS = math.Sqrt(headSum / float64(half))
	}
	if rms > 0 {
		brightness = math.Sqrt(diff/n) / rms
	}
	return rms, brightness, headRMS
}

// spectralFlatness computes Wiener entropy (geometric mean / arithmetic mean of power spectrum)
// across 500-6000 Hz for a single 10 ms onset block.
func (d *detector) spectralFlatness(b []int16) float64 {
	var mean float64
	for _, v := range b {
		mean += float64(v)
	}
	mean /= float64(len(b))

	n := len(b)
	if n > block {
		n = block
	}
	for i := 0; i < n; i++ {
		d.fftBuf[i] = complex(float32(float64(b[i])-mean)*clapHann[i], 0)
	}
	for i := n; i < fftSize; i++ {
		d.fftBuf[i] = 0
	}
	clapFFT.Forward(d.fftBuf[:])

	var sumP, sumLogP float64
	bins := sfmBinHi - sfmBinLo + 1
	for k := sfmBinLo; k <= sfmBinHi; k++ {
		re := float64(real(d.fftBuf[k]))
		im := float64(imag(d.fftBuf[k]))
		p := re*re + im*im
		sumP += p
		if p < 1e-12 {
			p = 1e-12
		}
		sumLogP += math.Log(p)
	}
	arith := sumP / float64(bins)
	if arith <= 0 {
		return 0
	}
	sfm := math.Exp(sumLogP/float64(bins)) / arith
	if sfm > 1 {
		sfm = 1
	}
	return sfm
}

// add takes one block of samples and answers whether it ends a double clap.
func (d *detector) add(b []int16) bool {
	if len(b) == 0 {
		return false
	}
	rms, brightness, headRMS := measure(b)
	if d.blocks == 0 {
		d.floor = math.Max(rms, leastFloor) // the room as first heard, rather than learned up to from nothing
	}
	d.blocks++
	over := 20 * math.Log10(math.Max(rms, 1)/d.floor)
	headOver := 20 * math.Log10(math.Max(headRMS, 1)/d.floor)
	prevOver := d.prevOver
	prevHeadOver := d.prevHeadOver
	d.prevOver = over
	d.prevHeadOver = headOver

	maxBlocks := d.maxBlocks
	if maxBlocks <= 0 {
		maxBlocks = 20
	}

	var ended *clap
	switch {
	case d.inClap < 0:
		// A sharp start comes from room level on the previous block, or—when a clap straddles a 10 ms
		// block boundary—from room level in the first half of the previous block rising into this one.
		// After clap 1 (or during clatter cooldown), also allow a sharp jump over a reverb tail.
		splitStart := prevHeadOver < onsetFrom && over > prevOver
		reverbStart := (d.claps > 0 || d.cooldown > 0) &&
			(over-prevOver >= reverbJump || (over > prevOver && over-prevHeadOver >= reverbJump))
		sharp := prevOver < onsetFrom || splitStart || reverbStart
		brightOK := brightness >= d.bright && (d.maxBright <= 0 || brightness <= d.maxBright)
		if over >= d.over && sharp && brightOK {
			sfm := d.spectralFlatness(b)
			if d.minSFM > 0 && sfm < d.minSFM {
				if d.trace != nil {
					d.trace("tonal", over, prevOver, brightness, sfm, 0, d.sinceFirst*10)
				}
			} else {
				d.inClap, d.peak, d.onsetBright, d.onsetSFM = 0, over, brightness, sfm
			}
		} else if over >= d.over && sharp && d.maxBright > 0 && brightness > d.maxBright {
			// High-frequency metallic/ceramic clink during clatter still refreshes cooldown.
			if d.cooldown > 0 {
				d.cooldown = d.cooldownLen()
			}
		}
	default:
		d.inClap++
		d.peak = math.Max(d.peak, over)
		switch {
		case over <= d.peak-clapDrop:
			ended = &clap{peak: d.peak, blocks: d.inClap, bright: d.onsetBright, sfm: d.onsetSFM}
			d.inClap = -1
		case d.inClap > maxBlocks:
			// Loud for too long: not a clap. Whatever was counted is not a double clap either.
			if d.trace != nil {
				d.trace("too_long", d.peak, prevOver, d.onsetBright, d.onsetSFM, d.inClap, d.sinceFirst*10)
			}
			d.inClap, d.claps, d.unlikeStreak, d.cooldown = -1, 0, 0, d.cooldownLen()
		}
	}

	// The room's level, from blocks that are not a clap. Freeze d.floor in both directions while
	// waiting for clap 2 or trailing quiet so neither a decaying pre-clap floor nor clap 1's reverb
	// tail shifts clap 2's relative dB and causes a false unlike rejection.
	if d.inClap < 0 && ended == nil {
		if d.cooldown > 0 {
			d.cooldown--
		}
		if d.claps == 0 {
			if rms < d.floor {
				d.floor = math.Max(d.floor+(rms-d.floor)*floorDown, leastFloor)
			} else {
				d.floor = math.Max(d.floor+(rms-d.floor)*floorUp, leastFloor)
			}
		}
	}

	if d.claps > 0 {
		d.sinceFirst++
	}
	if ended != nil {
		if d.cooldown > 0 {
			if d.trace != nil {
				d.trace("cooldown", ended.peak, prevOver, ended.bright, ended.sfm, ended.blocks, d.cooldown*10)
			}
			d.cooldown, d.claps, d.unlikeStreak = d.cooldownLen(), 0, 0
			return false
		}
		switch {
		case d.claps == 1 && d.sinceFirst >= twoApartMin && d.sinceFirst <= twoApartMax && d.alike(d.first, *ended):
			d.claps, d.quiet, d.unlikeStreak = 2, 0, 0
			d.next = pair{first: d.first, second: *ended, apart: d.sinceFirst}
			if d.trace != nil {
				d.trace("pair_pending", ended.peak, d.first.peak, ended.bright, ended.sfm, ended.blocks, d.sinceFirst*10)
			}
		case d.claps == 1 && d.sinceFirst < twoApartMin:
			// Rapid multi-hit / clatter: do not promote the bounce into clap 1 of a trailing pair.
			if d.trace != nil {
				d.trace("too_close", ended.peak, d.first.peak, ended.bright, ended.sfm, ended.blocks, d.sinceFirst*10)
			}
			d.claps, d.unlikeStreak, d.cooldown = 0, 0, d.cooldownLen()
		case d.claps == 1 && d.sinceFirst <= twoApartMax:
			// Dissimilar impact inside the pair window. In Strict (kitchen) mode, 2+ consecutive unlike hits
			// (3+ dissimilar impacts) indicate kitchen clatter and enter clatterCooldown. In Normal (bedroom)
			// mode, promote the impact so human retries are never trapped in a cooldown loop.
			if d.clatterUnlike {
				d.unlikeStreak++
				if d.unlikeStreak >= 2 {
					if d.trace != nil {
						d.trace("clatter_unlike", ended.peak, d.first.peak, ended.bright, ended.sfm, ended.blocks, d.sinceFirst*10)
					}
					d.claps, d.unlikeStreak, d.cooldown = 0, 0, d.cooldownLen()
					return false
				}
			}
			if d.trace != nil {
				d.trace("unlike", ended.peak, d.first.peak, ended.bright, ended.sfm, ended.blocks, d.sinceFirst*10)
			}
			d.claps, d.sinceFirst, d.first = 1, 0, *ended
		default:
			if d.trace != nil {
				if d.claps == 1 {
					d.trace("too_far", ended.peak, d.first.peak, ended.bright, ended.sfm, ended.blocks, d.sinceFirst*10)
				} else {
					d.trace("first", ended.peak, prevOver, ended.bright, ended.sfm, ended.blocks, 0)
				}
			}
			d.unlikeStreak = 0
			d.claps, d.sinceFirst, d.first = 1, 0, *ended
		}
		return false
	}
	if d.claps == 1 && d.sinceFirst > twoApartMax {
		d.claps, d.unlikeStreak = 0, 0
	}
	if d.claps == 2 {
		if d.inClap >= 0 {
			if d.trace != nil {
				d.trace("third_clap", over, prevOver, brightness, d.onsetSFM, d.quiet, d.next.apart*10)
			}
			d.claps, d.unlikeStreak, d.cooldown = 0, 0, d.cooldownLen()
			return false
		}
		d.quiet++
		if d.quiet >= quietAfter {
			d.claps, d.unlikeStreak = 0, 0
			d.heard = d.next
			return true
		}
	}
	return false
}

// alike is whether two claps are as alike as two by one person are.
func (d *detector) alike(a, b clap) bool {
	if math.Abs(a.peak-b.peak) > d.alikeDB || abs(a.blocks-b.blocks) > d.alikeBlocks {
		return false
	}
	if d.alikeBright > 0 && math.Abs(a.bright-b.bright) > d.alikeBright {
		return false
	}
	return true
}

func abs(n int) int {
	if n < 0 {
		return -n
	}
	return n
}

// reset forgets everything but the room's level, for when the device made a sound or was listening.
func (d *detector) reset() {
	d.inClap, d.claps, d.sinceFirst, d.quiet, d.cooldown, d.unlikeStreak = -1, 0, 0, 0, 0, 0
}
