package clap

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"
)

func loadWAV16k(t *testing.T, path string) []int16 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	// Find "data" chunk
	off := 12
	for off+8 <= len(b) {
		id := string(b[off : off+4])
		sz := int(binary.LittleEndian.Uint32(b[off+4 : off+8]))
		off += 8
		if id == "data" {
			end := off + sz
			if end > len(b) {
				end = len(b)
			}
			n := (end - off) / 2
			out := make([]int16, n)
			for i := range out {
				out[i] = int16(binary.LittleEndian.Uint16(b[off+i*2:]))
			}
			return out
		}
		off += sz
		if sz%2 == 1 {
			off++
		}
	}
	t.Fatalf("no data chunk in %s", path)
	return nil
}

func TestNeuralParityWithPython(t *testing.T) {
	raw, err := os.ReadFile("/tmp/clap_golden.json")
	if err != nil {
		t.Skip("no /tmp/clap_golden.json")
	}
	var g struct {
		WAV        string  `json:"wav"`
		PeakSample int     `json:"peak_sample"`
		Mel00      float64 `json:"mel_0_0"`
		Mel510     float64 `json:"mel_5_10"`
		Mel1020    float64 `json:"mel_10_20"`
		Prob       float64 `json:"prob"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}

	x := loadWAV16k(t, g.WAV)
	patch := make([]int16, nnPatchSamples)
	for i := range patch {
		idx := g.PeakSample - nnPreSamples + i
		if idx >= 0 && idx < len(x) {
			patch[i] = x[idx]
		}
	}

	sc, err := newNeuralScorer()
	if err != nil {
		t.Fatalf("newNeuralScorer: %v", err)
	}
	mel := sc.extractMel(patch)
	check := func(name string, got float32, want float64) {
		if math.Abs(float64(got)-want) > 1e-3 {
			t.Errorf("%s: got %.6f want %.6f (diff %.6f)", name, got, want, math.Abs(float64(got)-want))
		}
	}
	check("mel[0,0]", mel[0], g.Mel00)
	check("mel[5,10]", mel[5*nnMels+10], g.Mel510)
	check("mel[10,20]", mel[10*nnMels+20], g.Mel1020)

	t0 := time.Now()
	const iters = 50
	var prob float64
	for range iters {
		prob, err = sc.Score(patch)
		if err != nil {
			t.Fatalf("Score: %v", err)
		}
	}
	avgMs := float64(time.Since(t0).Microseconds()) / float64(iters) / 1000.0
	t.Logf("Go TFLite prob=%.6f vs Python=%.6f (diff=%.6f) | avg inference=%.3f ms", prob, g.Prob, math.Abs(prob-g.Prob), avgMs)
	if math.Abs(prob-g.Prob) > 1e-3 {
		t.Fatalf("prob mismatch: Go=%.6f Python=%.6f", prob, g.Prob)
	}
}

func runStream(t *testing.T, cfg neuralConfig, pcm []int16) []neuralPair {
	t.Helper()
	d, err := newNeuralDetector(cfg)
	if err != nil {
		t.Fatalf("newNeuralDetector: %v", err)
	}
	var fires []neuralPair
	// Pad 600 ms of silence at end so quiet tail can complete on short clips
	padded := make([]int16, len(pcm)+9600)
	copy(padded, pcm)
	for off := 0; off+block <= len(padded); off += block {
		if d.add(padded[off : off+block]) {
			fires = append(fires, d.heard)
		}
	}
	return fires
}

func TestNeuralHouseBenchmark(t *testing.T) {
	corpus := "/Users/cynthia.bai/home-backbone/verification/clap-corpus"
	if _, err := os.Stat(corpus); err != nil {
		t.Skip("no house corpus")
	}

	// 1. Cynthia full session (54.6s)
	cyn := loadWAV16k(t, filepath.Join(corpus, "raw-sessions/cynthia-kitchen-20261215-210454.wav"))
	cynFires := runStream(t, neuralStrict, cyn)
	t.Logf("=== Cynthia full 54.6s kitchen session (neuralStrict): %d fires ===", len(cynFires))
	for i, f := range cynFires {
		t.Logf("  Fire %2d: t=%.2fs | p1=%.3f p2=%.3f (mean=%.3f) | db=%.1f/%.1f | gap=%dms",
			i+1, float64(f.first.sampleIdx)/16000.0, f.first.prob, f.second.prob,
			0.5*(f.first.prob+f.second.prob), f.first.peakDB, f.second.peakDB, f.apartMS)
	}

	// 2. Stuart full session (60.1s)
	stu := loadWAV16k(t, filepath.Join(corpus, "raw-sessions/stuart-kitchen-20261215-211028.wav"))
	stuFires := runStream(t, neuralStrict, stu)
	t.Logf("=== Stuart full 60.1s kitchen session (neuralStrict): %d fires ===", len(stuFires))
	for i, f := range stuFires {
		t.Logf("  Fire %2d: t=%.2fs | p1=%.3f p2=%.3f (mean=%.3f) | db=%.1f/%.1f | gap=%dms",
			i+1, float64(f.first.sampleIdx)/16000.0, f.first.prob, f.second.prob,
			0.5*(f.first.prob+f.second.prob), f.first.peakDB, f.second.peakDB, f.apartMS)
	}

	// 3. Raw Show real clips
	realFiles, _ := filepath.Glob(filepath.Join(corpus, "real-clips/*.wav"))
	sort.Strings(realFiles)
	t.Logf("=== Raw Show real-clap clips (%d) ===", len(realFiles))
	realPass := 0
	for _, p := range realFiles {
		fires := runStream(t, neuralStrict, loadWAV16k(t, p))
		if len(fires) > 0 {
			realPass++
		}
		t.Logf("  %-52s -> fires=%d", filepath.Base(p), len(fires))
	}
	t.Logf("Raw Show real clips passed: %d/%d", realPass, len(realFiles))

	// 4. Verified kitchen FP clips
	fpFiles, _ := filepath.Glob(filepath.Join(corpus, "fp-clips/*.wav"))
	sort.Strings(fpFiles)
	t.Logf("=== Verified kitchen FP clips (%d) ===", len(fpFiles))
	fpTriggers := 0
	for _, p := range fpFiles {
		fires := runStream(t, neuralStrict, loadWAV16k(t, p))
		if len(fires) > 0 {
			fpTriggers++
		}
		t.Logf("  %-52s -> fires=%d", filepath.Base(p), len(fires))
	}
	t.Logf("Kitchen FP clips triggered: %d/%d", fpTriggers, len(fpFiles))

	// 5. White-trash bedroom clips (tested with neuralNormal!)
	wtFiles, _ := filepath.Glob(filepath.Join(corpus, "white-trash-clips/*.wav"))
	sort.Strings(wtFiles)
	t.Logf("=== White-trash bedroom clips (%d, neuralNormal) ===", len(wtFiles))
	wtTriggers := 0
	for _, p := range wtFiles {
		fires := runStream(t, neuralNormal, loadWAV16k(t, p))
		if len(fires) > 0 {
			wtTriggers++
		}
		t.Logf("  %-52s -> fires=%d", filepath.Base(p), len(fires))
	}
	t.Logf("White-trash clips triggered: %d/%d", wtTriggers, len(wtFiles))

	// 5b. White-trash real bedroom claps (tested with neuralNormal!)
	wtRealFiles, _ := filepath.Glob(filepath.Join(corpus, "white-trash-real/*.wav"))
	sort.Strings(wtRealFiles)
	t.Logf("=== White-trash REAL bedroom claps (%d, neuralNormal) ===", len(wtRealFiles))
	wtRealPass := 0
	for _, p := range wtRealFiles {
		fires := runStream(t, neuralNormal, loadWAV16k(t, p))
		if len(fires) > 0 {
			wtRealPass++
		}
		t.Logf("  %-52s -> fires=%d", filepath.Base(p), len(fires))
	}
	t.Logf("White-trash real bedroom claps passed: %d/%d", wtRealPass, len(wtRealFiles))

	// 6. Continuous open domestic hard-negative stress test (FSD50K-eval + ESC50 fold 5)
	evalNegs, _ := filepath.Glob("/Users/cynthia.bai/projects/clap-model/data/fsd50k/neg_eval/*.wav")
	escNegs, _ := filepath.Glob("/Users/cynthia.bai/projects/clap-model/data/esc50/neg/*__5-*.wav")
	allNegs := append(evalNegs, escNegs...)
	sort.Strings(allNegs)
	if len(allNegs) > 0 {
		d, err := newNeuralDetector(neuralStrict)
		if err != nil {
			t.Fatal(err)
		}
		var totalSamples int64
		var fpByClass = map[string]int{}
		totalFPs := 0
		silence := make([]int16, 16000) // 1s silence separator between unrelated clips
		for _, p := range allNegs {
			pcm := loadWAV16k(t, p)
			totalSamples += int64(len(pcm))
			base := filepath.Base(p)
			cls := strings.SplitN(base, "__", 2)[0]
			for off := 0; off+block <= len(pcm); off += block {
				if d.add(pcm[off : off+block]) {
					totalFPs++
					fpByClass[cls]++
				}
			}
			for off := 0; off+block <= len(silence); off += block {
				if d.add(silence[off : off+block]) {
					totalFPs++
					fpByClass[cls]++
				}
			}
		}
		hours := float64(totalSamples) / 16000.0 / 3600.0
		t.Logf("=== Continuous Open Hard-Negative Stress Test (neuralStrict) ===")
		t.Logf("  Files=%d | Audio=%.2f hours | Total FPs=%d | FP/hour=%.2f", len(allNegs), hours, totalFPs, float64(totalFPs)/hours)
		for k, v := range fpByClass {
			t.Logf("    FP class %-32s: %d", k, v)
		}
	}
}
