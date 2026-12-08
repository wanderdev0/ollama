package gguf

// The per-token KV-cache arithmetic the scheduler's VRAM prior rests on. It lived on
// fs/ggml.KV until upstream deleted that package (98acec40) and is carried here, on the
// metadata type that replaced it, with the same behaviour.

// perBlock reads a per-block count that may be stored as a scalar, which broadcasts across
// every block, or as an array of one entry per block. Missing entries take the scalar
// value, or defaultValue when there is none -- the same reading fs/ggml applied.
func (m *Metadata) perBlock(key string, defaultValue uint64) []uint64 {
	value := m.KeyValue(key)
	var arr []uint64
	if n, ok := value.UintOK(); ok {
		arr = []uint64{n}
	} else if n, ok := value.IntOK(); ok && n >= 0 {
		arr = []uint64{uint64(n)}
	} else if us := value.Uints(); len(us) > 0 {
		arr = us
	} else if is := value.Ints(); len(is) > 0 {
		arr = make([]uint64, len(is))
		for i, v := range is {
			arr[i] = uint64(max(v, 0))
		}
	}
	if len(arr) == 1 {
		defaultValue = arr[0]
	}

	out := make([]uint64, m.BlockCount())
	for i := range out {
		if i < len(arr) {
			out[i] = arr[i]
		} else {
			out[i] = defaultValue
		}
	}
	return out
}

// HeadCount is attention.head_count for each block.
func (m *Metadata) HeadCount() []uint64 {
	return m.perBlock("attention.head_count", 1)
}

// HeadCountKV is attention.head_count_kv for each block.
func (m *Metadata) HeadCountKV() []uint64 {
	return m.perBlock("attention.head_count_kv", 1)
}

// HeadCountMin is the smallest attention.head_count of any block.
func (m *Metadata) HeadCountMin() uint64 {
	minimum, _ := m.uintRange("attention.head_count", 1)
	return minimum
}

// EmbeddingHeadCountMax is the widest head the embedding length implies.
func (m *Metadata) EmbeddingHeadCountMax() uint64 {
	if heads := m.HeadCountMin(); heads > 0 {
		return m.EmbeddingLength() / heads
	}
	return 0
}

// EmbeddingHeadCountK is the key head width, attention.key_length when published.
func (m *Metadata) EmbeddingHeadCountK() uint64 {
	return m.Uint("attention.key_length", m.EmbeddingHeadCountMax())
}

// EmbeddingHeadCountV is the value head width, attention.value_length when published.
func (m *Metadata) EmbeddingHeadCountV() uint64 {
	return m.Uint("attention.value_length", m.EmbeddingHeadCountMax())
}

// signedInts reads an integer array of either signedness.
func (m *Metadata) signedInts(key string) []int64 {
	value := m.KeyValue(key)
	if is := value.Ints(); len(is) > 0 {
		return is
	}
	us := value.Uints()
	out := make([]int64, len(us))
	for i, u := range us {
		out[i] = int64(u)
	}
	return out
}

// AttentionLayers reports, for each block, whether that block carries an attention KV
// cache.
//
// attention.head_count and attention.head_count_kv are frequently stored as scalars,
// which broadcast across every block. For a hybrid architecture — recurrent layers
// interleaved with attention, e.g. qwen4exp (Gated DeltaNet + sparse attention) — the
// head counts therefore cannot distinguish an attention block from a recurrent one, and
// treating every block as attention overestimates the KV cache by the ratio of total
// blocks to attention blocks. When the architecture publishes a per-block
// attention.compress_ratios array it is authoritative: entries are non-zero exactly on
// the blocks that run attention.
func (m *Metadata) AttentionLayers() []bool {
	out := make([]bool, m.BlockCount())

	if ratios := m.signedInts("attention.compress_ratios"); len(ratios) > 0 {
		for i := range out {
			if i < len(ratios) {
				out[i] = ratios[i] != 0
			}
		}
		return out
	}

	heads, headsKV := m.HeadCount(), m.HeadCountKV()
	for i := range out {
		out[i] = i < len(heads) && i < len(headsKV) && heads[i] > 0 && headsKV[i] > 0
	}
	return out
}

// AttentionLayerCount returns the number of blocks that carry an attention KV cache.
func (m *Metadata) AttentionLayerCount() (n uint64) {
	for _, isAttention := range m.AttentionLayers() {
		if isAttention {
			n++
		}
	}
	return n
}

// KVCacheModelIsComplete reports whether KVCacheBytesPerToken can account for everything
// this architecture will allocate per token.
//
// The per-token figure models one cache of the published head dimensions. Some
// architectures allocate more than that and say so in their metadata without saying how
// much: a sparse-attention indexer keeps its own cache, and a latent-attention model
// compresses into dimensions that are not the published ones. Where those markers are
// present the estimate is a lower bound rather than an estimate, and the difference grows
// with context -- which is the direction that overcommits a device.
//
// This does not try to model those caches. Guessing a second architecture badly is worse
// than knowing the first is incomplete, because a caller that knows can measure instead.
func (m *Metadata) KVCacheModelIsComplete() bool {
	// A vision model reserves memory for its projector -- worst-case for the largest image
	// it accepts -- and a graph for the encoder, and neither is a function of the weights
	// or the context. The per-token figure below describes neither, and the tensor sum it
	// accompanies counts the projector's weights but not what running it costs. Measured on
	// qwen2.5vl:3b at 8k, that is 2211 MiB of reservation and 705 of encoder graph against
	// a 2291 MiB estimate: more than half the load is outside the model.
	if m.Uint("vision.block_count") > 0 {
		return false
	}

	return m.kvCacheAttentionIsComplete()
}

func (m *Metadata) kvCacheAttentionIsComplete() bool {
	for _, key := range []string{
		// A sparse-attention indexer keeps a cache of its own, sized independently.
		"attention.indexer.head_count",
		"attention.indexer.key_length",
		// Latent attention compresses K and V into dimensions the published head lengths
		// do not describe.
		"attention.key_length_mla",
		"attention.value_length_mla",
		// The same compression, named differently. DeepSeek-V2 publishes only the rank of
		// the latent it compresses into, and the published head lengths then describe
		// dimensions the cache does not hold. Measured on deepseek-v2:16b at 128k, the
		// per-token figure is 17.63 GiB low over the load -- and low is the direction that
		// overcommits a device, unlike the sliding-window case, which is high.
		"attention.kv_lora_rank",
		// Restored 2026-09-07. These were listed, removed, and are now back: they do
		// describe an architecture this cannot model, but the measurement they route to
		// used to be wrong for exactly these models, because they carry an MTP draft head
		// and the probe could not total a two-model fit output -- it read the draft's
		// 16635 MiB as the cost of a load that used 26982. Marking them incomplete then
		// traded a safe over-prediction for an unsafe under-prediction.
		//
		// The probe now reads the fit pass's own "projected to use" figure, which accounts
		// for the shared weights, so a draft model measures correctly: 26823 MiB against
		// 26985 used. The reason for holding these back is gone.
		//
		"full_attention_interval",
		"ssm.conv_kernel",
		"ssm.state_size",
		// A hybrid attention/SSM stack runs attention on only some of its layers and a
		// recurrent state on the rest, and the recurrent state does not grow with context
		// at all. full_attention_interval says how sparse the attention is; the per-token
		// figure below has no way to express "and the other layers cost nothing per
		// token", so it charges every layer. Measured on qwen3.8:27b at 128k -- 65 layers,
		// attention every 4th -- 49.01 GiB predicted against 26.35 GiB used.
		// The same stack seen from the other side: ssm.* means recurrent layers are
		// present, whether or not the interval is published.
		// Sliding-window attention holds a fixed window on most layers instead of the
		// whole context, and often at a narrower head width than the published one. The
		// per-token figure below charges every attention layer full context at full width,
		// which for these architectures is not slightly high but wrong by orders of
		// magnitude: measured on gemma4:12b at 128k, 89.02 GiB predicted against 9.98 GiB
		// actually used. Modelling it needs the layer pattern, which is not reliably
		// published; saying the estimate is incomplete routes the caller to measurement,
		// which gets it right.
		"attention.sliding_window",
	} {
		if m.Has(key) {
			return false
		}
	}
	return true
}

// KVCacheBytesPerToken reports how many bytes of attention KV cache one token of context
// occupies, summed over the blocks that actually run attention.
//
// Each such block holds a key and a value vector per KV head, so its width is
// head_count_kv * (key_length + value_length). key_length and value_length are read from
// the model rather than derived as embedding_length/head_count: architectures increasingly
// set a head dimension that is not that ratio, and deriving it is then wrong by whatever
// factor separates the two. Qwen3.8-Flash-Next publishes key_length 256 against an implied
// 2560/24, so the derived figure is off by more than 2x.
//
// Elements are assumed to be 2 bytes, matching the default f16 cache. A quantized cache is
// smaller, so this is an upper bound for one.
//
// This covers the caches the metadata describes. An architecture that allocates a further
// cache the metadata does not describe uses more than this, and the shortfall grows with
// context; measuring a load is the only way to capture that.
func (m *Metadata) KVCacheBytesPerToken() uint64 {
	headsKV := m.HeadCountKV()
	width := m.EmbeddingHeadCountK() + m.EmbeddingHeadCountV()

	var total uint64
	for i, isAttention := range m.AttentionLayers() {
		if !isAttention || i >= len(headsKV) {
			continue
		}
		total += headsKV[i] * width * 2
	}
	return total
}
