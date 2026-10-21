package server

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestChatStreamsToolCallDeltas(t *testing.T) {
	gin.SetMode(gin.TestMode)

	output := "<tool_call>\n<function=python_exec>\n<parameter=code>\nfor i in range(3):\n    print(i < 2)\n</parameter>\n</function>\n</tool_call>"
	mock := mockRunner{
		CompletionFn: func(ctx context.Context, r llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
			for i := 0; i < len(output); i += 4 {
				fn(llm.CompletionResponse{Content: output[i:min(i+4, len(output))]})
			}
			fn(llm.CompletionResponse{Done: true, DoneReason: llm.DoneReasonStop})
			return nil
		},
	}

	s := newServerWithMockRunner(t, &mock)
	createParserModel(t, s, "tool-deltas", "qwen3.5")

	stream := true
	w := createRequest(t, s.ChatHandler, api.ChatRequest{
		Model:    "tool-deltas",
		Messages: []api.Message{{Role: "user", Content: "count"}},
		Stream:   &stream,
		Think:    &api.ThinkValue{Value: false},
		Tools: []api.Tool{{Type: "function", Function: api.ToolFunction{
			Name: "python_exec",
			Parameters: api.ToolFunctionParameters{Type: "object", Properties: func() *api.ToolPropertiesMap {
				props := api.NewToolPropertiesMap()
				props.Set("code", api.ToolProperty{Type: api.PropertyType{"string"}})
				return props
			}()},
		}}},
	})
	if w.Code != http.StatusOK {
		t.Fatalf("status %d: %s", w.Code, w.Body.String())
	}

	var deltas []api.ToolCallDelta
	var calls []api.ToolCall
	var deltaLines int
	scanner := bufio.NewScanner(strings.NewReader(w.Body.String()))
	for scanner.Scan() {
		var resp api.ChatResponse
		if err := json.Unmarshal(scanner.Bytes(), &resp); err != nil {
			t.Fatalf("decode %q: %v", scanner.Text(), err)
		}
		if len(resp.Message.ToolCallDeltas) > 0 {
			deltaLines++
		}
		deltas = append(deltas, resp.Message.ToolCallDeltas...)
		calls = append(calls, resp.Message.ToolCalls...)
	}

	if len(calls) != 1 {
		t.Fatalf("got %d whole calls, want 1", len(calls))
	}
	if deltaLines < 5 {
		t.Errorf("deltas came in %d lines, want them spread over the stream", deltaLines)
	}
	if deltas[0].ID == "" || deltas[0].Function.Name != "python_exec" {
		t.Errorf("first delta %+v, want an id and the name", deltas[0])
	}
	var args strings.Builder
	for i, d := range deltas {
		if d.Index != 0 {
			t.Fatalf("delta %d has index %d", i, d.Index)
		}
		if i > 0 && (d.ID != "" || d.Function.Name != "") {
			t.Errorf("delta %d repeats the id or name: %+v", i, d)
		}
		args.WriteString(d.Function.Arguments)
	}
	if want := calls[0].Function.Arguments.String(); args.String() != want {
		t.Errorf("deltas join to %s, want %s", args.String(), want)
	}
	if calls[0].ID != deltas[0].ID {
		t.Errorf("whole call id %q, first delta id %q", calls[0].ID, deltas[0].ID)
	}
}
