package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/template"
)

type tokenizeFunc func(context.Context, string) ([]int, error)

// chatPrompt accepts a list of messages and returns the prompt and media that should be used for the next chat turn.
// chatPrompt truncates any messages that exceed the context window of the model, making sure to always include 1) the
// latest message and 2) system messages
func chatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (prompt string, media []llm.MediaData, _ error) {
	prompt, _, media, err := chatPromptWithSuffix(ctx, m, tokenize, opts, msgs, tools, think, truncate, "")
	return prompt, media, err
}

// chatPromptWithSuffix is chatPrompt with an ephemeral suffix appended to the last
// message. It also returns the suffix's byte offset in the prompt: where a render of the
// same messages without it parts from this one, capped at the suffix's own position. 0
// means no suffix, or no render to compare (MLX image prompts).
func chatPromptWithSuffix(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool, suffix string) (prompt string, suffixOffset int, media []llm.MediaData, _ error) {
	if suffix != "" && len(msgs) > 0 {
		msgs = slices.Clone(msgs)
		msgs[len(msgs)-1].Content += suffix
	} else {
		suffix = ""
	}

	var system []api.Message

	// TODO: This is only a truncation heuristic; llama-server handles the
	// actual image/media inputs. Replace this with projector/model-aware media
	// token accounting so image history is neither over-packed nor over-trimmed.
	// Clip images are represented as 768 tokens, each an embedding.
	imageNumTokens := 768

	lastMsgIdx := len(msgs) - 1
	currMsgIdx := 0

	if truncate {
		// Start with all messages and remove from the front until it fits in context
		for i := 0; i <= lastMsgIdx; i++ {
			// Collect system messages from the portion we're about to skip
			system = make([]api.Message, 0)
			for j := range i {
				if msgs[j].Role == "system" {
					system = append(system, msgs[j])
				}
			}

			p, err := renderPrompt(m, append(system, msgs[i:]...), tools, think)
			if err != nil {
				return "", 0, nil, err
			}

			s, err := tokenize(ctx, p)
			if err != nil {
				return "", 0, nil, err
			}

			ctxLen := len(s)
			if m.ProjectorPaths != nil {
				for _, msg := range msgs[i:] {
					ctxLen += imageNumTokens * len(msg.Images)
				}
			}

			if ctxLen <= opts.NumCtx {
				currMsgIdx = i
				break
			}

			// Must always include at least the last message
			if i == lastMsgIdx {
				currMsgIdx = lastMsgIdx
				break
			}
		}
	}

	if currMsgIdx > 0 {
		slog.Debug("truncating input messages which exceed context length", "truncated", len(msgs[currMsgIdx:]))
	}

	renderMsgs, media, err := imageTaggedMessages(m, msgs, currMsgIdx, false)
	if err != nil {
		return "", 0, nil, err
	}

	renderMsgs = append(system, renderMsgs[currMsgIdx:]...)
	if len(media) > 0 && m.IsMLX() && m.Config.Renderer == "inkling2" {
		prompt, offsets, err := renderers.RenderInkling2WithImages(renderMsgs, tools, think)
		if err != nil {
			return "", 0, nil, err
		}
		for i := range media {
			media[i].TagOffsets = offsets[media[i].ID]
		}
		return prompt, 0, media, nil
	}

	p, err := renderPrompt(m, renderMsgs, tools, think)
	if err != nil {
		return "", 0, nil, err
	}
	if suffix == "" {
		return p, 0, media, nil
	}

	refMsgs := slices.Clone(renderMsgs)
	last := &refMsgs[len(refMsgs)-1]
	last.Content = strings.TrimSuffix(last.Content, suffix)
	ref, err := renderPrompt(m, refMsgs, tools, think)
	if err != nil {
		return "", 0, nil, err
	}

	return p, ephemeralSuffixOffset(p, ref, suffix), media, nil
}

// ephemeralSuffixOffset is where the renders with and without the suffix part, capped at
// the suffix's position in case its first bytes match the template's closing text. A
// template that renders earlier text differently once the suffix is there parts them
// sooner; the checkpoint then lands before the suffix, and that is logged. A gap of
// whitespace alone is a template trimming the content's end, which is harmless.
func ephemeralSuffixOffset(full, ref, suffix string) int {
	k := 0
	for k < len(full) && k < len(ref) && full[k] == ref[k] {
		k++
	}
	at := strings.LastIndex(full, suffix)
	if at < 0 || (k < at && strings.TrimSpace(full[k:at]) != "") {
		slog.Warn("ephemeral suffix: the template rendered earlier text differently with the suffix", "parted_at", k, "suffix_at", at)
	}
	if at >= 0 && at < k {
		return at
	}
	return k
}

func imageTaggedMessages(m *Model, msgs []api.Message, start int, clearImages bool) ([]api.Message, []llm.MediaData, error) {
	renderMsgs := slices.Clone(msgs)
	var media []llm.MediaData

	for cnt, msg := range renderMsgs[start:] {
		if m.Config.Renderer == "molmo3" && msg.Role == "system" {
			continue
		}
		if slices.Contains(m.Config.ModelFamilies, "mllama") && len(msg.Images) > 1 {
			return nil, nil, errors.New("this model only supports one image while more than one image requested")
		}

		var prefix string
		prompt := msg.Content

		for _, i := range msg.Images {
			mediaData := llm.NewMediaData(len(media), i)
			media = append(media, mediaData)

			if m.Config.Renderer != "" {
				continue
			}

			// The prompt marker is still image-named for compatibility with
			// existing templates and llama-server media marker replacement.
			imgTag := fmt.Sprintf("[img-%d]", mediaData.ID)
			if !strings.Contains(prompt, "[img]") {
				prefix += imgTag
			} else {
				prompt = strings.Replace(prompt, "[img]", imgTag, 1)
			}
		}

		if m.Config.Renderer == "" {
			renderMsgs[start+cnt].Content = prefix + prompt
		}
		if clearImages {
			renderMsgs[start+cnt].Images = nil
		}
	}

	return renderMsgs, media, nil
}

func renderPrompt(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	if m.Config.Renderer != "" {
		rendererName := resolveRendererName(m)
		rendered, err := renderers.RenderWithRenderer(rendererName, msgs, tools, think)
		if err != nil {
			return "", err
		}
		return rendered, nil
	}

	var b bytes.Buffer
	thinkVal := false
	thinkLevel := ""
	if think != nil {
		thinkVal = think.Bool()
		thinkLevel = think.String()
	}
	if err := m.Template.Execute(&b, template.Values{Messages: msgs, Tools: tools, Think: thinkVal, ThinkLevel: thinkLevel, IsThinkSet: think != nil}); err != nil {
		return "", err
	}
	return b.String(), nil
}
