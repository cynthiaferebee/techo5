package clap

import (
	_ "embed"
	"fmt"
	"math"
	"sync"

	"github.com/HuskerMinion/techo5/echod/internal/lib/fft"
	"github.com/HuskerMinion/techo5/echod/internal/lib/tflite"
)

//go:embed assets/clap.tflite
var clapModelBytes []byte

const (
	nnSampleRate   = 16000
	nnPatchSamples = 3200 // 200 ms (-40 ms pre-peak to +160 ms post-peak)
	nnPreSamples   = 640  // 40 ms before peak
	nnPostSamples  = nnPatchSamples - nnPreSamples
	nnWinLen       = 400 // 25 ms Hann window
	nnFFTSize      = 512 // zero-padded real FFT (31.25 Hz / bin)
	nnNBins        = nnFFTSize/2 + 1
	nnHop          = 128 // 8 ms hop
	nnFrames       = (nnPatchSamples-nnWinLen)/nnHop + 1 // 22
	nnMels         = 40
	nnFMin         = 80.0
	nnFMax         = 7600.0
	nnLogEps       = 1e-6

	// Streaming ring holds 1.0 s (16,000 samples) so any pending peak up to +164 ms post-peak
	// plus its -44 ms pre-context is always cleanly addressable by absolute sample index.
	nnRingSize    = 16000
	nnSubHopShift = 64 // +/- 4 ms (half of 8 ms STFT hop) for sub-hop phase smoothing
)

var (
	nnInitOnce sync.Once
	nnHann     [nnWinLen]float32
	nnMelFB    [nnMels][nnNBins]float32
	nnModel    *tflite.Model
	nnModelErr error
)

func initNeuralAssets() {
	nnInitOnce.Do(func() {
		for i := range nnHann {
			nnHann[i] = float32(0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(nnWinLen-1))))
		}
		hzToMel := func(hz float64) float64 { return 2595.0 * math.Log10(1.0+hz/700.0) }
		melToHz := func(m float64) float64 { return 700.0 * (math.Pow(10.0, m/2595.0) - 1.0) }
		mLo, mHi := hzToMel(nnFMin), hzToMel(nnFMax)
		var hzPts [nnMels + 2]float64
		for i := range hzPts {
			m := mLo + (mHi-mLo)*float64(i)/float64(nnMels+1)
			hzPts[i] = melToHz(m)
		}
		for m := 0; m < nnMels; m++ {
			fl, fc, fr := hzPts[m], hzPts[m+1], hzPts[m+2]
			for k := 0; k < nnNBins; k++ {
				f := (float64(nnSampleRate) / 2.0) * float64(k) / float64(nnNBins-1)
				if f >= fl && f <= fc && fc > fl {
					nnMelFB[m][k] = float32((f - fl) / (fc - fl))
				} else if f > fc && f <= fr && fr > fc {
					nnMelFB[m][k] = float32((fr - f) / (fr - fc))
				}
			}
		}
		nnModel, nnModelErr = tflite.Parse(clapModelBytes)
	})
}

// neuralScorer runs the embedded single-clap TFLite model on 200 ms patches.
// Not safe for concurrent use.
type neuralScorer struct {
	interp *tflite.Interpreter
	fft    *fft.FFT
	fftBuf [nnFFTSize]complex64
	power  [nnNBins]float32
	patch  [nnPatchSamples]float32
	spec   [nnFrames * nnMels]float32
}

func newNeuralScorer() (*neuralScorer, error) {
	initNeuralAssets()
	if nnModelErr != nil {
		return nil, fmt.Errorf("clap model parse: %w", nnModelErr)
	}
	in, err := tflite.New(nnModel)
	if err != nil {
		return nil, fmt.Errorf("clap model interp: %w", err)
	}
	return &neuralScorer{
		interp: in,
		fft:    fft.New(nnFFTSize),
	}, nil
}

// extractMel computes the canonical (22, 40) standardized log-mel spectrogram of a 3200-sample int16 patch.
func (s *neuralScorer) extractMel(samples []int16) []float32 {
	var sum float64
	n := len(samples)
	if n > nnPatchSamples {
		n = nnPatchSamples
	}
	for i := 0; i < n; i++ {
		v := float32(samples[i]) / 32768.0
		s.patch[i] = v
		sum += float64(v)
	}
	for i := n; i < nnPatchSamples; i++ {
		s.patch[i] = 0
	}
	mean := float32(sum / float64(nnPatchSamples))
	var peak float32
	for i := 0; i < nnPatchSamples; i++ {
		v := s.patch[i] - mean
		s.patch[i] = v
		if a := float32(math.Abs(float64(v))); a > peak {
			peak = a
		}
	}
	if peak > 1e-6 {
		inv := 1.0 / peak
		for i := 0; i < nnPatchSamples; i++ {
			s.patch[i] *= inv
		}
	}

	var specSum float64
	for f := 0; f < nnFrames; f++ {
		start := f * nnHop
		for i := 0; i < nnWinLen; i++ {
			s.fftBuf[i] = complex(s.patch[start+i]*nnHann[i], 0)
		}
		for i := nnWinLen; i < nnFFTSize; i++ {
			s.fftBuf[i] = 0
		}
		s.fft.Forward(s.fftBuf[:])
		for k := 0; k < nnNBins; k++ {
			re := real(s.fftBuf[k])
			im := imag(s.fftBuf[k])
			s.power[k] = re*re + im*im
		}
		row := f * nnMels
		for m := 0; m < nnMels; m++ {
			var acc float32
			fb := &nnMelFB[m]
			for k := 0; k < nnNBins; k++ {
				if w := fb[k]; w != 0 {
					acc += w * s.power[k]
				}
			}
			v := float32(math.Log(float64(acc) + nnLogEps))
			s.spec[row+m] = v
			specSum += float64(v)
		}
	}

	tot := float64(nnFrames * nnMels)
	mu := specSum / tot
	var varSum float64
	for _, v := range s.spec {
		d := float64(v) - mu
		varSum += d * d
	}
	sd := math.Sqrt(varSum / tot)
	invSD := float32(1.0 / (sd + 1e-5))
	muF := float32(mu)
	for i, v := range s.spec {
		z := (v - muF) * invSD
		if z < -5.0 {
			z = -5.0
		} else if z > 5.0 {
			z = 5.0
		}
		s.spec[i] = z
	}
	return s.spec[:]
}

// Score returns the probability in [0, 1] that the 200 ms patch is a hand clap.
func (s *neuralScorer) Score(samples []int16) (float64, error) {
	mel := s.extractMel(samples)
	inp := s.interp.Input(0)
	copy(inp.F32, mel)
	if err := s.interp.Invoke(); err != nil {
		return 0, err
	}
	out := s.interp.Output(0)
	if len(out.F32) == 0 {
		return 0, fmt.Errorf("clap model produced empty output")
	}
	return float64(out.F32[0]), nil
}

// neuralConfig configures the two-stage streaming neural double-clap detector.
type neuralConfig struct {
	minOverDB     float64 // loose onset gate over room floor (dB)
	minJumpDB     float64 // sharp rise over previous block (dB)
	minSingleProb float64 // minimum neural probability for each clap
	minPairMean   float64 // minimum average probability across the two claps
	apartMinMs    int     // minimum gap between clap peaks (ms)
	apartMaxMs    int     // maximum gap between clap peaks (ms)
	quietAfterMs  int     // quiet tail after clap 2 before emitting (rejects applause)
}

var (
	// neuralStrict is for reverberant kitchens (big-mama): tight spacing + high neural confidence.
	// Focal-loss calibrated thresholds (alpha=0.25, gamma=2.0) with 3-offset (-4/0/+4 ms) mean scoring.
	neuralStrict = neuralConfig{
		minOverDB:     20.0,
		minJumpDB:     6.0,
		minSingleProb: 0.56,
		minPairMean:   0.62,
		apartMinMs:    140,
		apartMaxMs:    420,
		quietAfterMs:  350,
	}
	// neuralNormal is for dry bedrooms (white-trash): wider slow-clap window, 24 dB quiet-room floor.
	neuralNormal = neuralConfig{
		minOverDB:     24.0,
		minJumpDB:     6.0,
		minSingleProb: 0.46,
		minPairMean:   0.50,
		apartMinMs:    140,
		apartMaxMs:    750,
		quietAfterMs:  350,
	}
)

type pendingPeak struct {
	sampleIdx int64   // absolute sample index of peak amplitude
	peakDB    float64 // peak dB over room floor
	bright    float64 // onset brightness (diagnostic)
	sfm       float64 // onset SFM (diagnostic)
}

type scoredClap struct {
	sampleIdx int64
	peakDB    float64
	prob      float64
	bright    float64
	sfm       float64
}

type neuralPair struct {
	first, second scoredClap
	apartMS       int
}

// neuralDetector runs the loose DSP onset gate + embedded TFLite single-clap CNN + double-clap pairing.
type neuralDetector struct {
	cfg    neuralConfig
	scorer *neuralScorer

	ring        [nnRingSize]int16
	totalSample int64
	patchBuf    [nnPatchSamples]int16

	floor        float64
	prevOver     float64
	prevHeadOver float64
	blocks       int

	// Onset peak tracking: after a sharp rise, refine the exact peak over up to 3 blocks (30 ms).
	inOnset     bool
	onsetBlocks int
	onsetPeakDB float64
	onsetAbsMax int32
	onsetPeakAt int64
	onsetBright float64
	lastGateAt  int64

	pending []pendingPeak

	// Confirmed clap pairing state
	hasFirst     bool
	first        scoredClap
	hasPair      bool
	candidate    neuralPair
	pairQuietEnd  int64 // sample index when quiet tail finishes and pair fires
	applauseUntil int64 // suppress trailing applause bursts for 800 ms after 3rd clap

	heard neuralPair
	trace func(kind string, db, prevDB, prob, otherProb float64, apartMS int)
}

func newNeuralDetector(cfg neuralConfig) (*neuralDetector, error) {
	sc, err := newNeuralScorer()
	if err != nil {
		return nil, err
	}
	return &neuralDetector{
		cfg:        cfg,
		scorer:     sc,
		floor:      leastFloor,
		lastGateAt: -nnSampleRate,
	}, nil
}

func (d *neuralDetector) reset() {
	d.inOnset = false
	d.onsetBlocks = 0
	d.pending = d.pending[:0]
	d.hasFirst = false
	d.hasPair = false
	d.applauseUntil = 0
}

func (d *neuralDetector) readRing(startIdx int64, dst []int16) {
	for i := range dst {
		idx := startIdx + int64(i)
		if idx < 0 || idx >= d.totalSample || d.totalSample-idx > nnRingSize {
			dst[i] = 0
			continue
		}
		dst[i] = d.ring[idx%nnRingSize]
	}
}

// add consumes one 10 ms (160-sample) block and returns true when a confirmed double clap completes.
func (d *neuralDetector) add(b []int16) bool {
	if len(b) == 0 {
		return false
	}
	blockStart := d.totalSample
	for _, v := range b {
		d.ring[d.totalSample%nnRingSize] = v
		d.totalSample++
	}

	rms, brightness, headRMS := measure(b)
	if d.blocks == 0 {
		d.floor = math.Max(rms, leastFloor)
	}
	d.blocks++

	over := 20 * math.Log10(math.Max(rms, 1)/d.floor)
	headOver := 20 * math.Log10(math.Max(headRMS, 1)/d.floor)
	prevOver := d.prevOver
	prevHeadOver := d.prevHeadOver
	d.prevOver = over
	d.prevHeadOver = headOver

	// Find max abs sample in this block for accurate peak localization.
	var blkMax int32
	var blkMaxOff int
	for i, v := range b {
		a := int32(v)
		if a < 0 {
			a = -a
		}
		if a > blkMax {
			blkMax = a
			blkMaxOff = i
		}
	}

	// Stage 1: Loose sharp-onset gate (refract 110 ms so a single clap's reverb never double-queues).
	const minRefractSamples = 110 * nnSampleRate / 1000
	if !d.inOnset {
		splitStart := prevHeadOver < 8.0 && over > prevOver
		jumpStart := (over-prevOver >= d.cfg.minJumpDB) || (over > prevOver && over-prevHeadOver >= d.cfg.minJumpDB)
		sharp := prevOver < 8.0 || splitStart || jumpStart
		if over >= d.cfg.minOverDB && sharp && (blockStart-d.lastGateAt) >= minRefractSamples {
			d.inOnset = true
			d.onsetBlocks = 1
			d.onsetPeakDB = over
			d.onsetAbsMax = blkMax
			d.onsetPeakAt = blockStart + int64(blkMaxOff)
			d.onsetBright = brightness
		}
	} else {
		d.onsetBlocks++
		if over > d.onsetPeakDB {
			d.onsetPeakDB = over
		}
		if blkMax > d.onsetAbsMax {
			d.onsetAbsMax = blkMax
			d.onsetPeakAt = blockStart + int64(blkMaxOff)
		}
		// Finalize peak localization after 3 blocks (30 ms) or once level drops.
		if d.onsetBlocks >= 3 || over < d.onsetPeakDB-4.0 {
			d.inOnset = false
			d.lastGateAt = d.onsetPeakAt
			if len(d.pending) < 8 {
				d.pending = append(d.pending, pendingPeak{
					sampleIdx: d.onsetPeakAt,
					peakDB:    d.onsetPeakDB,
					bright:    d.onsetBright,
				})
			}
		}
	}

	// Update room floor only on quiet/non-onset blocks (freeze floor during active claps).
	if !d.inOnset && over < d.cfg.minOverDB {
		if rms < d.floor {
			d.floor = math.Max(d.floor+(rms-d.floor)*floorDown, leastFloor)
		} else {
			d.floor = math.Max(d.floor+(rms-d.floor)*floorUp, leastFloor)
		}
	}

	// Stage 2: Score any pending peaks whose +164 ms post-peak window is now complete.
	// Average across (-4 ms, 0 ms, +4 ms) half-STFT-hop shifts to remove STFT phase sensitivity
	// on crisp dry-bedroom impulses while reducing single-frame noise false positives.
	keep := d.pending[:0]
	for _, pk := range d.pending {
		if d.totalSample < pk.sampleIdx+nnPostSamples+nnSubHopShift {
			keep = append(keep, pk)
			continue
		}
		var probSum float64
		var okCount int
		for _, off := range [3]int64{-nnSubHopShift, 0, nnSubHopShift} {
			d.readRing(pk.sampleIdx+off-nnPreSamples, d.patchBuf[:])
			p, err := d.scorer.Score(d.patchBuf[:])
			if err != nil {
				continue
			}
			probSum += p
			okCount++
		}
		if okCount == 0 {
			continue
		}
		prob := probSum / float64(okCount)
		sc := scoredClap{
			sampleIdx: pk.sampleIdx,
			peakDB:    pk.peakDB,
			prob:      prob,
			bright:    pk.bright,
		}
		d.onScored(sc)
	}
	d.pending = keep

	// Stage 3: Emit confirmed double clap once its quiet tail finishes with no 3rd clap.
	if d.hasPair && d.totalSample >= d.pairQuietEnd {
		d.hasPair = false
		d.hasFirst = false
		d.heard = d.candidate
		return true
	}
	return false
}

func (d *neuralDetector) onScored(sc scoredClap) {
	if sc.prob < d.cfg.minSingleProb {
		if d.trace != nil {
			d.trace("nn_reject", sc.peakDB, 0, sc.prob, 0, 0)
		}
		return
	}

	// Suppress trailing claps during post-applause cooldown.
	if sc.sampleIdx < d.applauseUntil {
		d.applauseUntil = sc.sampleIdx + 800*nnSampleRate/1000
		if d.trace != nil {
			d.trace("nn_applause_cd", sc.peakDB, 0, sc.prob, 0, 0)
		}
		return
	}

	// A 3rd confirmed clap inside the quiet tail cancels the pair and starts an 800 ms applause cooldown.
	if d.hasPair {
		apartMS := int((sc.sampleIdx - d.candidate.second.sampleIdx) * 1000 / nnSampleRate)
		if d.trace != nil {
			d.trace("nn_third", sc.peakDB, d.candidate.second.peakDB, sc.prob, d.candidate.second.prob, apartMS)
		}
		d.hasPair = false
		d.hasFirst = false
		d.applauseUntil = sc.sampleIdx + 800*nnSampleRate/1000
		return
	}

	if d.hasFirst {
		apartMS := int((sc.sampleIdx - d.first.sampleIdx) * 1000 / nnSampleRate)
		meanProb := 0.5 * (d.first.prob + sc.prob)
		switch {
		case apartMS >= d.cfg.apartMinMs && apartMS <= d.cfg.apartMaxMs && meanProb >= d.cfg.minPairMean:
			d.candidate = neuralPair{first: d.first, second: sc, apartMS: apartMS}
			d.hasPair = true
			d.hasFirst = false
			// Quiet tail measured from clap 2's peak (so total delay = quietAfterMs, e.g. 350 ms).
			d.pairQuietEnd = sc.sampleIdx + int64(d.cfg.quietAfterMs)*nnSampleRate/1000
			if d.trace != nil {
				d.trace("nn_pair_pending", sc.peakDB, d.first.peakDB, sc.prob, d.first.prob, apartMS)
			}
			return
		case apartMS < d.cfg.apartMinMs:
			if d.trace != nil {
				d.trace("nn_too_close", sc.peakDB, d.first.peakDB, sc.prob, d.first.prob, apartMS)
			}
			d.hasFirst = false
			return
		case apartMS <= d.cfg.apartMaxMs:
			// Both passed single threshold but pair mean below minPairMean: promote newer clap.
			if d.trace != nil {
				d.trace("nn_low_mean", sc.peakDB, d.first.peakDB, sc.prob, d.first.prob, apartMS)
			}
			d.first = sc
			return
		}
	}

	d.hasFirst = true
	d.first = sc
	if d.trace != nil {
		d.trace("nn_first", sc.peakDB, 0, sc.prob, 0, 0)
	}
}

func (p neuralPair) toPair() pair {
	return pair{
		first:  clap{peak: p.first.peakDB, bright: p.first.bright, prob: p.first.prob},
		second: clap{peak: p.second.peakDB, bright: p.second.bright, prob: p.second.prob},
		apart:  p.apartMS / 10,
	}
}
