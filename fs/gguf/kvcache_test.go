package gguf

import (
	"maps"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// The tests below came from fs/ggml when upstream deleted it (98acec40). They describe
// metadata as a literal map, as they did there; testKV turns one into a Metadata.
type testKV map[string]any

func (kv testKV) metadata() *Metadata {
	m := &Metadata{values: make(map[string]Value, len(kv))}
	for k, v := range kv {
		m.values[k] = Value{value: v}
	}
	return m
}

func (kv testKV) AttentionLayers() []bool      { return kv.metadata().AttentionLayers() }
func (kv testKV) AttentionLayerCount() uint64  { return kv.metadata().AttentionLayerCount() }
func (kv testKV) KVCacheBytesPerToken() uint64 { return kv.metadata().KVCacheBytesPerToken() }
func (kv testKV) KVCacheModelIsComplete() bool { return kv.metadata().KVCacheModelIsComplete() }

func TestAttentionLayers(t *testing.T) {
	cases := []struct {
		name  string
		kv    testKV
		want  []bool
		count uint64
	}{
		{
			// Hybrid architecture: the scalar head counts broadcast to every block, so only
			// the per-block compress ratios distinguish attention blocks from recurrent ones.
			name: "per-block compress ratios override broadcast scalars",
			kv: testKV{
				"general.architecture":          "abc",
				"abc.block_count":               uint32(8),
				"abc.attention.head_count":      uint32(24),
				"abc.attention.head_count_kv":   uint32(2),
				"abc.attention.compress_ratios": []int32{0, 0, 0, 4, 0, 0, 0, 4},
			},
			want:  []bool{false, false, false, true, false, false, false, true},
			count: 2,
		},
		{
			// Without per-block metadata the scalar head counts apply to every block, which
			// is the correct answer for a non-hybrid model.
			name: "scalar head counts mark every block as attention",
			kv: testKV{
				"general.architecture":        "abc",
				"abc.block_count":             uint32(4),
				"abc.attention.head_count":    uint32(8),
				"abc.attention.head_count_kv": uint32(2),
			},
			want:  []bool{true, true, true, true},
			count: 4,
		},
		{
			// Architectures that publish per-layer head counts already distinguish recurrent
			// blocks with a zero head count; that path must keep working.
			name: "per-layer head counts mark zero-head blocks as recurrent",
			kv: testKV{
				"general.architecture":        "abc",
				"abc.block_count":             uint32(4),
				"abc.attention.head_count":    []int32{8, 0, 8, 0},
				"abc.attention.head_count_kv": []int32{2, 0, 2, 0},
			},
			want:  []bool{true, false, true, false},
			count: 2,
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			if diff := cmp.Diff(tt.kv.AttentionLayers(), tt.want); diff != "" {
				t.Errorf("unexpected attention layers (-got +want):\n%s", diff)
			}

			if got := tt.kv.AttentionLayerCount(); got != tt.count {
				t.Errorf("unexpected attention layer count: got=%d want=%d", got, tt.count)
			}
		})
	}
}

func TestKVCacheBytesPerToken(t *testing.T) {
	cases := []struct {
		name string
		kv   testKV
		want uint64
	}{
		{
			// Qwen3.8-Flash-Next: 48 blocks with attention on every fourth, 2 KV heads, and
			// a published head dimension of 256 that is nothing like embedding_length /
			// head_count (2560/24 = 106). Deriving the dimension instead of reading it is
			// wrong by more than 2x here. Verified against the runtime, which reports
			// 6144 MiB of cache over 262144 cells: 6144 MiB / 262144 = 24576 bytes.
			name: "published key and value lengths are used",
			kv: testKV{
				"general.architecture":          "abc",
				"abc.block_count":               uint32(48),
				"abc.embedding_length":          uint32(2560),
				"abc.attention.head_count":      uint32(24),
				"abc.attention.head_count_kv":   uint32(2),
				"abc.attention.key_length":      uint32(256),
				"abc.attention.value_length":    uint32(256),
				"abc.attention.compress_ratios": repeatRatios(48, 4),
			},
			want: 12 * 2 * (256 + 256) * 2,
		},
		{
			// Without published dimensions the head dimension is embedding_length divided by
			// the head count, which is the historical behaviour and still correct for the
			// architectures that do not publish it.
			name: "head dimension is derived when not published",
			kv: testKV{
				"general.architecture":        "abc",
				"abc.block_count":             uint32(4),
				"abc.embedding_length":        uint32(64),
				"abc.attention.head_count":    uint32(8),
				"abc.attention.head_count_kv": uint32(2),
			},
			want: 4 * 2 * (8 + 8) * 2,
		},
		{
			// Recurrent blocks hold no attention cache, so a hybrid must not be charged for
			// all of its blocks.
			name: "recurrent blocks contribute nothing",
			kv: testKV{
				"general.architecture":          "abc",
				"abc.block_count":               uint32(8),
				"abc.embedding_length":          uint32(64),
				"abc.attention.head_count":      uint32(8),
				"abc.attention.head_count_kv":   uint32(2),
				"abc.attention.compress_ratios": []int32{0, 0, 0, 4, 0, 0, 0, 4},
			},
			want: 2 * 2 * (8 + 8) * 2,
		},
		{
			// Per-layer KV head counts vary across blocks and each block must be charged its
			// own width rather than a single representative value.
			name: "per-layer kv head counts are summed individually",
			kv: testKV{
				"general.architecture":        "abc",
				"abc.block_count":             uint32(3),
				"abc.embedding_length":        uint32(64),
				"abc.attention.head_count":    []uint32{8, 8, 8},
				"abc.attention.head_count_kv": []uint32{1, 2, 4},
			},
			want: (1 + 2 + 4) * (8 + 8) * 2,
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.kv.KVCacheBytesPerToken(); got != tt.want {
				t.Errorf("KVCacheBytesPerToken() = %d, want %d", got, tt.want)
			}
		})
	}
}

// repeatRatios builds a per-block compress ratio array with a non-zero entry on every
// nth block, matching how hybrid architectures interleave attention.
func repeatRatios(blocks, interval int) []int32 {
	out := make([]int32, blocks)
	for i := interval - 1; i < blocks; i += interval {
		out[i] = int32(interval)
	}
	return out
}

// TestKVCacheModelIsCompleteRejectsSlidingWindow guards the largest prediction error this
// has produced. Sliding-window attention holds a fixed window on most layers, and often at
// a narrower head width; KVCacheBytesPerToken charges every attention layer full context at
// full width. On gemma4:12b at 128k that is 89.02 GiB predicted against 9.98 GiB used --
// not an imprecision but a different model of the architecture. Reporting the estimate as
// incomplete is what sends the caller to measure instead.
// TestKVCacheModelIsCompleteRejectsLatentAttention covers both spellings of the same
// mechanism. An architecture that compresses K and V into a latent does not hold a cache of
// the published head dimensions, and the two families in circulation say so differently:
// one publishes key_length_mla, the other only the rank it compresses into. Missing the
// second was worth 17.63 GiB of under-prediction on deepseek-v2:16b at 128k.
func TestKVCacheModelIsCompleteRejectsLatentAttention(t *testing.T) {
	for name, key := range map[string]string{
		"explicit mla dimensions": "deepseek2.attention.key_length_mla",
		"latent rank only":        "deepseek2.attention.kv_lora_rank",
	} {
		t.Run(name, func(t *testing.T) {
			kv := testKV{
				"general.architecture":             "deepseek2",
				"deepseek2.attention.head_count":   uint32(16),
				"deepseek2.attention.key_length":   uint32(192),
				"deepseek2.attention.value_length": uint32(128),
				key:                                uint32(512),
			}
			if kv.KVCacheModelIsComplete() {
				t.Error("a latent-attention model was treated as described by the published head lengths")
			}
		})
	}
}

func TestKVCacheModelIsCompleteRejectsSlidingWindow(t *testing.T) {
	full := testKV{
		"general.architecture":          "gemma4",
		"gemma4.attention.head_count":   uint32(16),
		"gemma4.attention.key_length":   uint32(512),
		"gemma4.attention.value_length": uint32(512),
	}
	if !full.KVCacheModelIsComplete() {
		t.Fatal("an architecture with nothing unusual in its metadata was reported incomplete")
	}

	// The keys gemma4 actually publishes, from a real model on a two-card host.
	swa := maps.Clone(full)
	swa["gemma4.attention.sliding_window"] = uint32(1024)
	swa["gemma4.attention.key_length_swa"] = uint32(256)
	swa["gemma4.attention.value_length_swa"] = uint32(256)
	if swa.KVCacheModelIsComplete() {
		t.Error("sliding-window attention was treated as fully described by the per-token estimate")
	}
}

// TestKVCacheModelIsCompleteRejectsHybridRecurrent covers a case that was deliberately
// left uncorrected until 2026-09-07, and the reason it could be corrected is worth keeping.
//
// A hybrid attention/SSM stack runs attention on a fraction of its layers and a recurrent
// state on the rest, and that state does not grow with context -- but the per-token figure
// charges every layer a cache that does. On qwen3.8:27b at 128k that was 49.01 GiB
// predicted against 26.35 GiB used.
//
// Reporting it incomplete routes it to the fit probe, which was the right answer in
// principle and the wrong one in practice: these models carry an MTP draft head, the fit
// pass then describes two models, and the probe summed breakdown rows -- reading the
// draft's 16635 MiB as the cost of a load that used 26982. That traded a safe
// over-prediction for an unsafe under-prediction, so the marker was withheld.
//
// The probe now reads the pass's own "projected to use" figure, which accounts for the
// weights the two breakdowns share, so a draft model measures correctly. The marker is set.
func TestKVCacheModelIsCompleteRejectsHybridRecurrent(t *testing.T) {
	kv := testKV{
		"general.architecture":           "qwen35",
		"qwen35.attention.head_count":    uint32(24),
		"qwen35.attention.key_length":    uint32(256),
		"qwen35.attention.value_length":  uint32(256),
		"qwen35.full_attention_interval": uint32(4),
		"qwen35.ssm.conv_kernel":         uint32(4),
		"qwen35.ssm.state_size":          uint32(128),
	}
	if kv.KVCacheModelIsComplete() {
		t.Error("a hybrid attention/SSM stack was treated as fully described by the " +
			"per-token estimate, so it will never be measured")
	}
}

// A recurrent stack that publishes ssm.* without an attention interval is the same
// mechanism seen from the other side, and must also be measured.
func TestKVCacheModelIsCompleteRejectsRecurrentWithoutInterval(t *testing.T) {
	kv := testKV{
		"general.architecture":           "granite",
		"granite.attention.head_count":   uint32(24),
		"granite.attention.key_length":   uint32(128),
		"granite.attention.value_length": uint32(128),
		"granite.ssm.conv_kernel":        uint32(4),
		"granite.ssm.state_size":         uint32(128),
	}
	if kv.KVCacheModelIsComplete() {
		t.Error("a recurrent stack was treated as fully described by the per-token estimate")
	}
}

// TestKVCacheModelIsCompleteRejectsVision covers the largest term the estimate omits for the
// models this box cares most about. A vision model reserves memory for its projector, sized
// for the largest image it accepts, and a graph for the encoder; neither is a function of the
// weights or the context, so neither appears in a per-token figure plus a tensor sum.
// Measured on qwen2.5vl:3b at 8k: 2211 MiB of projector reservation and 705 of encoder graph
// against a 2291 MiB estimate, so more than half the load was outside the model.
func TestKVCacheModelIsCompleteRejectsVision(t *testing.T) {
	text := testKV{
		"general.architecture":            "qwen25vl",
		"qwen25vl.attention.head_count":   uint32(16),
		"qwen25vl.attention.key_length":   uint32(128),
		"qwen25vl.attention.value_length": uint32(128),
	}
	if !text.KVCacheModelIsComplete() {
		t.Fatal("a model with no vision tower was reported incomplete")
	}

	vision := maps.Clone(text)
	vision["qwen25vl.vision.block_count"] = uint32(32)
	if vision.KVCacheModelIsComplete() {
		t.Error("a vision model was treated as described by weights and per-token cost alone")
	}
}
