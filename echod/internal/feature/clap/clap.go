// Package clap listens for a double clap and tells Home Assistant: an automation turns a light on, or stops
// something, on two claps in the room, the way the palm over the camera already does on a Show
// (feature/presence). It works on every device, the Dot included, since it is the microphones that hear it.
//
// Off unless somebody turns it on. Nothing leaves the device except the gesture event: the microphones are
// read on the device, as the wake word engine already reads them. It does not listen while the device makes
// a sound of its own, is in a request or a call, or plays music, since then what it hears is mostly that.
//
// It hears one microphone as captured, before the echo canceler, the noise reduction and the leveler: the
// leveler turns a sudden loud sound down in the frame it arrives in, which is exactly the jump a clap is.
package clap

import (
	"context"
	"encoding/binary"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	esphome "github.com/ygelfand/go-esphome-device"

	"github.com/HuskerMinion/techo5/echod/internal/component"
	"github.com/HuskerMinion/techo5/echod/internal/config"
	"github.com/HuskerMinion/techo5/echod/internal/feature/media"
	"github.com/HuskerMinion/techo5/echod/internal/feature/phone"
	"github.com/HuskerMinion/techo5/echod/internal/feature/ring"
	"github.com/HuskerMinion/techo5/echod/internal/feature/talkback"
	"github.com/HuskerMinion/techo5/echod/internal/feature/voice"
	"github.com/HuskerMinion/techo5/echod/internal/hardware/mic"
	"github.com/HuskerMinion/techo5/echod/internal/hardware/speaker"
	"github.com/HuskerMinion/techo5/echod/internal/lib/audio"
)

func init() {
	component.Register(component.Device, Get(), component.Order(7))
}

// GestureEvent is the event Home Assistant gets, the same as the palm over the camera's (presence), so one
// automation can take either: gesture "double_clap", and the device's name.
const GestureEvent = "esphome.techo5_gesture"

// playingLevel is the speaker loopback's RMS above which the device is taken to be making a sound: the
// chimes and beeps the speaker plays without a claim (volume, mute, doorbell, feedback) are not seen by
// busy, but they are in the loopback captured with the microphones. Silence there is a few counts.
const playingLevel = 64

// busyEvery is how often, in blocks, the device is asked whether it is busy with a sound of its own, and
// busyAfter how long it is still taken for busy once it says it is not: the speaker goes on sounding for a
// moment after its queue runs out, and the room rings after that.
const (
	busyEvery = 10
	busyAfter = 250 * time.Millisecond
)

// clipSamples is 2.5 seconds of 16 kHz mono audio kept in a RAM ring buffer for diagnostic WAV dumps
// in /tmp/clap-clips (tmpfs, auto-pruned to clipKeep files) whenever a double_clap event fires.
const (
	clipSamples = 16000 * 5 / 2
	clipKeep    = 10
)

type ringBuf struct {
	buf  [clipSamples]int16
	pos  int
	full bool
}

func (r *ringBuf) write(b []int16) {
	for _, v := range b {
		r.buf[r.pos] = v
		r.pos++
		if r.pos >= len(r.buf) {
			r.pos = 0
			r.full = true
		}
	}
}

func (r *ringBuf) snapshotPCM() []byte {
	n := r.pos
	start := 0
	if r.full {
		n = len(r.buf)
		start = r.pos
	}
	pcm := make([]byte, n*2)
	for i := 0; i < n; i++ {
		idx := (start + i) % len(r.buf)
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(r.buf[idx]))
	}
	return pcm
}

func saveClip(dir string, pcm []byte, p pair) {
	if dir == "" || len(pcm) == 0 {
		return
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		slog.Warn("clap clip dir failed", "err", err)
		return
	}
	apartMS := p.apart * block * 1000 / 16000
	var name string
	if p.first.prob > 0 || p.second.prob > 0 {
		name = fmt.Sprintf("clap-%s-p%.2f_%.2f-db%.0f-%dms.wav",
			time.Now().Format("20060102-150405"),
			p.first.prob, p.second.prob,
			math.Min(p.first.peak, p.second.peak),
			apartMS,
		)
	} else {
		name = fmt.Sprintf("clap-%s-db%.0f-b%.2f-sfm%.2f-%dms.wav",
			time.Now().Format("20060102-150405"),
			math.Min(p.first.peak, p.second.peak),
			p.first.bright,
			math.Min(p.first.sfm, p.second.sfm),
			apartMS,
		)
	}
	path := filepath.Join(dir, name)
	if err := audio.WriteWAV(path, pcm, 16000, 1); err != nil {
		slog.Warn("clap clip write failed", "path", path, "err", err)
		return
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	var wavs []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".wav") {
			wavs = append(wavs, e.Name())
		}
	}
	sort.Strings(wavs)
	for len(wavs) > clipKeep {
		_ = os.Remove(filepath.Join(dir, wavs[0]))
		wavs = wavs[1:]
	}
}

// Clap is the switch, how strict it is, and the listening behind them.
type Clap struct {
	on    *esphome.Switch
	sense *esphome.Select

	// busy and heard are the device; replaced in tests.
	busy    func() bool
	heard   func(pair)
	clipDir string
	useDSP  bool

	mu        sync.Mutex
	enabled   bool
	limits    limits
	neuralCfg neuralConfig
	wake    chan struct{}

	// played is when the loopback last carried a sound (monoOf), in UnixNano.
	played atomic.Int64
}

var (
	once   sync.Once
	shared *Clap
)

// Get is the one.
func Get() *Clap {
	once.Do(func() {
		shared = build()
		shared.clipDir = "/tmp/clap-clips"
	})
	return shared
}

func build() *Clap {
	c := &Clap{
		on: &esphome.Switch{Base: esphome.Base{
			ObjectID: "clap_gesture", Name: "Clap gesture", Icon: "mdi:hand-clap",
			Category: esphome.CategoryConfig, DeviceID: component.DeviceMicrophone,
		}},
		sense: &esphome.Select{Base: esphome.Base{
			ObjectID: "clap_sensitivity", Name: "Clap sensitivity", Icon: "mdi:hand-clap",
			Category: esphome.CategoryConfig, DeviceID: component.DeviceMicrophone,
		}},
		busy:   busy,
		heard:  fire,
		limits:    normal,
		neuralCfg: neuralNormal,
		wake:   make(chan struct{}, 1),
	}
	component.Bind(c.sense, config.ClapSenses(), c.setSense, config.Set().Microphone().ClapSense)
	c.on.OnCommand = func(on bool) {
		c.set(on)
		if err := config.Set().Microphone().Claps(on); err != nil {
			slog.Error("saving the clap gesture failed", "err", err)
		}
	}
	return c
}

func (c *Clap) Name() string { return "clap gesture" }

func (c *Clap) Entities() []esphome.Entity { return []esphome.Entity{c.on, c.sense} }

func (c *Clap) Restore(cfg config.Config) {
	c.set(cfg.Microphone.Claps)
	slog.Info("restored", "what", c.on.ObjectID, "using", cfg.Microphone.Claps)
	component.Restore(c.sense, cfg.Microphone.ClapSense, c.setSense)
}

// setSense chooses Normal's limits or Strict's, taken up by the listening at its next block.
func (c *Clap) setSense(v config.ClapSense) config.ClapSense {
	if v != config.ClapStrict {
		v = config.ClapNormal
	}
	c.mu.Lock()
	c.limits = normal
	c.neuralCfg = neuralNormal
	if v == config.ClapStrict {
		c.limits = strict
		c.neuralCfg = neuralStrict
	}
	c.mu.Unlock()
	return v
}

func (c *Clap) currentLimits() limits {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.limits
}

func (c *Clap) currentNeuralConfig() neuralConfig {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.neuralCfg
}

func (c *Clap) set(on bool) {
	c.on.Set(on)
	c.mu.Lock()
	c.enabled = on
	c.mu.Unlock()
	select {
	case c.wake <- struct{}{}:
	default:
	}
}

func (c *Clap) isOn() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.enabled
}

// busy is whether the device is making or taking a sound that is not the room.
func busy() bool {
	playing, _ := media.Get().Playing()
	return voice.Get().Busy() || phone.Get().Busy() || talkback.Get().Busy() || ring.IsSounding() ||
		speaker.Sound().Busy() || playing || media.Get().ExternalPlaying()
}

// fire tells Home Assistant, with what the two claps measured, so an automation can leave out what it
// learns is not a clap in its room: how far over the room each peaked, in dB, how bright each started,
// spectral flatness (SFM) at onset, and the time between them.
func fire(p pair) {
	apartMS := p.apart * block * 1000 / 16000
	data := map[string]string{
		"gesture":           "double_clap",
		"device":            config.Get().Device.Name,
		"first_db":          strconv.FormatFloat(p.first.peak, 'f', 1, 64),
		"second_db":         strconv.FormatFloat(p.second.peak, 'f', 1, 64),
		"first_brightness":  strconv.FormatFloat(p.first.bright, 'f', 2, 64),
		"second_brightness": strconv.FormatFloat(p.second.bright, 'f', 2, 64),
		"first_sfm":         strconv.FormatFloat(p.first.sfm, 'f', 2, 64),
		"second_sfm":        strconv.FormatFloat(p.second.sfm, 'f', 2, 64),
		"apart_ms":          strconv.Itoa(apartMS),
	}
	if p.first.prob > 0 || p.second.prob > 0 {
		data["detector"] = "neural"
		data["first_prob"] = strconv.FormatFloat(p.first.prob, 'f', 3, 64)
		data["second_prob"] = strconv.FormatFloat(p.second.prob, 'f', 3, 64)
		slog.Info("clap gesture: a double clap (neural)",
			"first_prob", math.Round(p.first.prob*1000)/1000,
			"second_prob", math.Round(p.second.prob*1000)/1000,
			"first_db", math.Round(p.first.peak*10)/10,
			"second_db", math.Round(p.second.peak*10)/10,
			"apart_ms", apartMS)
	} else {
		slog.Info("clap gesture: a double clap", "first_db", p.first.peak, "second_db", p.second.peak,
			"first_bright", p.first.bright, "second_bright", p.second.bright,
			"first_sfm", p.first.sfm, "second_sfm", p.second.sfm, "apart_ms", apartMS)
	}
	component.Fire.Emit(component.Event{Name: GestureEvent, Data: data})
}

// Run listens while the switch is on.
func (c *Clap) Run(ctx context.Context) error {
	for {
		if !c.isOn() {
			select {
			case <-ctx.Done():
				return nil
			case <-c.wake:
			}
			continue
		}
		raw, unlisten := mic.Get().ListenRaw()
		c.listen(ctx, c.monoOf(raw))
		unlisten()
		if ctx.Err() != nil {
			return nil
		}
	}
}

// monoOf is one microphone's samples, as captured, from the raw capture, noting when the speaker's
// reference in the same capture carries a sound: the card's loopback, or where the board makes it in
// software (lib/echoref), what the speaker was sent, after the volume, so a speaker turned all the way
// down counts as quiet either way.
func (c *Clap) monoOf(raw <-chan []byte) <-chan []int16 {
	out := make(chan []int16, 8)
	go func() {
		defer close(out)
		for b := range raw {
			if sounding(mic.Reference(b)) {
				c.played.Store(time.Now().UnixNano())
			}
			select {
			case out <- mic.Mono(b):
			default: // behind: a frame lost is a clap perhaps missed, not the capture held up
			}
		}
	}()
	return out
}

// sounding is whether any loopback channel is above playingLevel.
func sounding(refs [][]int16) bool {
	for _, ch := range refs {
		if len(ch) == 0 {
			continue
		}
		var sum float64
		for _, v := range ch {
			sum += float64(v) * float64(v)
		}
		if math.Sqrt(sum/float64(len(ch))) > playingLevel {
			return true
		}
	}
	return false
}

// listen takes the microphones' frames a block at a time until the switch goes off or ctx ends.
func (c *Clap) listen(ctx context.Context, frames <-chan []int16) {
	var nn *neuralDetector
	var dsp *detector
	if !c.useDSP {
		var err error
		nn, err = newNeuralDetector(c.currentNeuralConfig())
		if err != nil {
			slog.Error("neural clap model load failed; falling back to DSP detector", "err", err)
		} else {
			slog.Info("clap detector: neural TFLite active")
			nn.trace = func(kind string, db, prevDB, prob, otherProb float64, apartMS int) {
				slog.Info("clap trace", "kind", kind,
					"db", math.Round(db*10)/10, "prev_db", math.Round(prevDB*10)/10,
					"prob", math.Round(prob*1000)/1000, "other_prob", math.Round(otherProb*1000)/1000,
					"apart_ms", apartMS)
			}
		}
	}
	if nn == nil {
		dsp = newDetector(c.currentLimits())
		dsp.trace = func(kind string, db, prevDB, bright, sfm float64, blocks, apartMS int) {
			slog.Info("clap trace", "kind", kind, "db", math.Round(db*10)/10, "prev_db", math.Round(prevDB*10)/10,
				"bright", math.Round(bright*100)/100, "sfm", math.Round(sfm*100)/100, "blocks", blocks, "apart_ms", apartMS)
		}
	}
	var ring ringBuf
	pending := make([]int16, 0, block*4)
	n := 0
	var quietFrom time.Time // when the device last said it was busy, plus busyAfter
	for {
		select {
		case <-ctx.Done():
			return
		case <-c.wake:
			if !c.isOn() {
				return
			}
		case f, ok := <-frames:
			if !ok {
				return
			}
			pending = append(pending, f...)
			used := 0
			for len(pending)-used >= block {
				b := pending[used : used+block]
				used += block
				ring.write(b)
				if n%busyEvery == 0 && c.busy() {
					quietFrom = time.Now().Add(busyAfter)
				}
				if p := c.played.Load(); p != 0 {
					if after := time.Unix(0, p).Add(busyAfter); after.After(quietFrom) {
						quietFrom = after
					}
				}
				n++
				if time.Now().Before(quietFrom) {
					if nn != nil {
						nn.reset()
					} else {
						dsp.reset()
					}
					continue
				}
				var fired bool
				var hp pair
				if nn != nil {
					nn.cfg = c.currentNeuralConfig()
					if nn.add(b) {
						fired = true
						hp = nn.heard.toPair()
					}
				} else {
					dsp.limits = c.currentLimits()
					if dsp.add(b) {
						fired = true
						hp = dsp.heard
					}
				}
				if fired && c.isOn() {
					if c.clipDir != "" {
						pcm := ring.snapshotPCM()
						p := hp
						go saveClip(c.clipDir, pcm, p)
					}
					c.heard(hp)
				}
			}
			pending = pending[:copy(pending, pending[used:])]
		}
	}
}
