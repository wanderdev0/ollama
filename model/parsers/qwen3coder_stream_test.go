package parsers

import (
	"encoding/json"
	"math/rand"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

type deltaParser interface {
	Parser
	ToolCallDeltaParser
}

type streamedCalls struct {
	calls []api.ToolCall
	args  map[int]string // the deltas' arguments, concatenated
	names map[int]string // the name the first delta carried
	early map[int]string // what had been streamed before the whole call came back
}

func streamChunks(t *testing.T, p deltaParser, chunks []string) streamedCalls {
	t.Helper()
	s := streamedCalls{args: map[int]string{}, names: map[int]string{}, early: map[int]string{}}
	for i, chunk := range chunks {
		before := map[int]string{}
		for k, v := range s.args {
			before[k] = v
		}
		_, _, calls, err := p.Add(chunk, i == len(chunks)-1)
		if err != nil {
			t.Fatalf("add %q: %v", chunk, err)
		}
		for _, d := range p.ToolCallDeltas() {
			if _, ok := s.args[d.Index]; !ok {
				s.names[d.Index] = d.Function.Name
			} else if d.Function.Name != "" {
				t.Errorf("call %d: name %q sent again", d.Index, d.Function.Name)
			}
			s.args[d.Index] += d.Function.Arguments
		}
		for _, c := range calls {
			s.early[c.Function.Index] = before[c.Function.Index]
		}
		s.calls = append(s.calls, calls...)
	}
	return s
}

// chunkings splits s into one piece, single bytes (which splits multibyte runes)
// and random sizes.
func chunkings(s string) map[string][]string {
	out := map[string][]string{"whole": {s}}
	var bytes []string
	for i := range len(s) {
		bytes = append(bytes, s[i:i+1])
	}
	out["bytes"] = bytes
	for seed := range 20 {
		r := rand.New(rand.NewSource(int64(seed)))
		var chunks []string
		for rest := s; rest != ""; {
			n := min(1+r.Intn(12), len(rest))
			chunks = append(chunks, rest[:n])
			rest = rest[n:]
		}
		out["random"+string(rune('a'+seed))] = chunks
	}
	return out
}

func argsJSON(t *testing.T, c api.ToolCall) string {
	t.Helper()
	b, err := json.Marshal(c.Function.Arguments)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestQwen3CoderToolCallDeltas(t *testing.T) {
	tools := []api.Tool{
		tool("python_exec", map[string]api.ToolProperty{
			"code": {Type: api.PropertyType{"string"}},
		}),
		tool("typed", map[string]api.ToolProperty{
			"count": {Type: api.PropertyType{"integer"}},
			"flag":  {Type: api.PropertyType{"boolean"}},
			"opts":  {Type: api.PropertyType{"object"}},
			"items": {Type: api.PropertyType{"array"}},
			"mixed": {AnyOf: []api.ToolProperty{{Type: api.PropertyType{"string"}}, {Type: api.PropertyType{"number"}}}},
			"text":  {Type: api.PropertyType{"string"}},
		}),
	}

	cases := []struct {
		name  string
		input string
		// early is what has been streamed, fed a byte at a time, before the
		// last byte of </tool_call>, one entry per call
		early []string
	}{
		{
			name: "code streams whole",
			input: "Let me run it.\n<tool_call>\n<function=python_exec>\n<parameter=code>\n" +
				"import os\nif a < b and c > d:\n    print(\"x & y </div>\", 'é漢🙂\\t\\\\')\nx<y\n\n" +
				"</parameter>\n</function>\n</tool_call>",
			early: []string{`{"code":"import os\nif a \u003c b and c \u003e d:\n    print(\"x \u0026 y \u003c/div\u003e\", 'é漢🙂\\t\\\\')\nx\u003cy\n"`},
		},
		{
			name:  "carriage return stops the stream",
			input: "<tool_call>\n<function=python_exec>\n<parameter=code>\na\r\nb\n</parameter>\n</function>\n</tool_call>",
			early: []string{`{"code":"a`},
		},
		{
			name:  "name=value tag in a value stops the stream",
			input: "<tool_call>\n<function=python_exec>\n<parameter=code>\nx = \"<a=b>\"\n</parameter>\n</function>\n</tool_call>",
			early: []string{`{"code":"x = \"`},
		},
		{
			name: "typed values go out when they close",
			input: "<tool_call>\n<function=typed>\n" +
				"<parameter=count>\n42\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n" +
				"<parameter=opts>\n{\"b\": 1, \"a\": [2]}\n</parameter>\n<parameter=items>\n[1, \"two\"]\n</parameter>\n" +
				"<parameter=mixed>\n3.5\n</parameter>\n<parameter=text>\n12\n</parameter>\n" +
				"</function>\n</tool_call>",
			early: []string{`{"count":42,"flag":true,"opts":{"a":[2],"b":1},"items":[1,"two"],"mixed":3.5,"text":"12"`},
		},
		{
			name: "null in any case is null",
			input: "<tool_call>\n<function=python_exec>\n<parameter=code>\nNULL\n</parameter>\n<parameter=other>\nnullable\n</parameter>\n" +
				"<parameter=third>\nnul\n</parameter>\n</function>\n</tool_call>",
			early: []string{`{"code":null,"other":"nullable","third":"nul"`},
		},
		{
			name:  "only one newline is trimmed at each end",
			input: "<tool_call>\n<function=python_exec>\n<parameter=code>\n\nx\n\n</parameter>\n</function>\n</tool_call>",
			early: []string{`{"code":"\nx\n"`},
		},
		{
			name:  "unknown tool streams as strings",
			input: "<tool_call>\n<function=nope>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>",
			early: []string{`{"n":"5"`},
		},
		{
			name: "text between parameters stops the stream",
			input: "<tool_call>\n<function=python_exec>\n<parameter=a>\n1\n</parameter>junk<parameter=b>\n2\n</parameter>\n" +
				"</function>\n</tool_call>",
			early: []string{`{"a":"1"`},
		},
		{
			name: "two calls",
			input: "<tool_call>\n<function=python_exec>\n<parameter=code>\n1\n</parameter>\n</function>\n</tool_call>\n" +
				"<tool_call>\n<function=typed>\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>",
			early: []string{`{"code":"1"`, `{"count":2`},
		},
	}

	for _, tc := range cases {
		for how, chunks := range chunkings(tc.input) {
			t.Run(tc.name+"/"+how, func(t *testing.T) {
				p := &Qwen3CoderParser{}
				p.Init(tools, nil, nil)
				got := streamChunks(t, p, chunks)
				if len(got.calls) != len(tc.early) {
					t.Fatalf("got %d calls, want %d", len(got.calls), len(tc.early))
				}
				if len(got.args) != len(got.calls) {
					t.Fatalf("deltas for %d calls, want %d", len(got.args), len(got.calls))
				}
				for _, c := range got.calls {
					i := c.Function.Index
					if want := argsJSON(t, c); got.args[i] != want {
						t.Errorf("call %d: deltas join to\n%s\nwant\n%s", i, got.args[i], want)
					}
					if got.names[i] != c.Function.Name {
						t.Errorf("call %d: first delta named %q, want %q", i, got.names[i], c.Function.Name)
					}
					if how == "bytes" && got.early[i] != tc.early[i] {
						t.Errorf("call %d: streamed before close\n%s\nwant\n%s", i, got.early[i], tc.early[i])
					}
				}
			})
		}
	}
}

// A parameter written twice keeps its first position and takes its last value,
// which is what a JSON parser does with a duplicate key, so the repeat streams as
// one and the pieces parse to the final call.
func TestQwen3CoderToolCallDeltasDuplicateParameter(t *testing.T) {
	tools := []api.Tool{tool("f", map[string]api.ToolProperty{"n": {Type: api.PropertyType{"integer"}}})}
	for _, tc := range []struct {
		name, input, final, joined string
		partial                    bool // the stream stopped, so the join does not parse
	}{
		{
			name: "string",
			input: "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n" +
				"<parameter=a>\n3\n</parameter>\n</function>\n</tool_call>",
			final:  `{"a":"3","b":"2"}`,
			joined: `{"a":"1","b":"2","a":"3"}`,
		},
		{
			name: "typed, repeated last",
			input: "<tool_call>\n<function=f>\n<parameter=n>\n1\n</parameter>\n<parameter=s>\nx\n</parameter>\n" +
				"<parameter=n>\n2\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>",
			final:  `{"n":3,"s":"x"}`,
			joined: `{"n":1,"s":"x","n":2,"n":3}`,
		},
		{
			// the stream stops at the \r, so the repeat cannot be sent and the pieces
			// stay short of the final call, as before
			name: "poisoned first",
			input: "<tool_call>\n<function=f>\n<parameter=a>\n1\r\n</parameter>\n<parameter=a>\n3\n</parameter>\n" +
				"</function>\n</tool_call>",
			final:   `{"a":"3"}`,
			joined:  `{"a":"1`,
			partial: true,
		},
	} {
		for how, chunks := range chunkings(tc.input) {
			t.Run(tc.name+"/"+how, func(t *testing.T) {
				p := &Qwen3CoderParser{}
				p.Init(tools, nil, nil)
				got := streamChunks(t, p, chunks)
				if len(got.calls) != 1 {
					t.Fatalf("got %d calls", len(got.calls))
				}
				if final := argsJSON(t, got.calls[0]); final != tc.final {
					t.Fatalf("final call %s, want %s", final, tc.final)
				}
				// fed one byte at a time the whole repeat streams; in larger chunks
				// the call can close before the repeat was sent, and then it goes
				// out as the final call's bytes
				if how == "bytes" && got.args[0] != tc.joined {
					t.Fatalf("deltas join to %s, want %s", got.args[0], tc.joined)
				}
				if tc.partial {
					return
				}
				var joined, final any
				if err := json.Unmarshal([]byte(got.args[0]), &joined); err != nil {
					t.Fatalf("deltas join to %s: %v", got.args[0], err)
				}
				if err := json.Unmarshal([]byte(tc.final), &final); err != nil || !reflect.DeepEqual(joined, final) {
					t.Fatalf("deltas join to %s, which is not %s", got.args[0], tc.final)
				}
			})
		}
	}
}

func TestQwen3CoderToolCallDeltasUnclosedCall(t *testing.T) {
	input := "<tool_call>\n<function=python_exec>\n<parameter=code>\nprint(1)"
	p := &Qwen3CoderParser{}
	p.Init(nil, nil, nil)
	got := streamChunks(t, p, chunkings(input)["bytes"])
	if len(got.calls) != 0 {
		t.Fatalf("got %d calls, want none", len(got.calls))
	}
	if want := `{"code":"print(1)`; got.args[0] != want || got.names[0] != "python_exec" {
		t.Fatalf("deltas %q named %q, want %q named python_exec", got.args[0], got.names[0], want)
	}
}

func TestQwen3CoderToolCallDeltasCoalesce(t *testing.T) {
	p := &Qwen3CoderParser{}
	p.Init(nil, nil, nil)
	_, _, calls, err := p.Add("<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>", true)
	if err != nil || len(calls) != 1 {
		t.Fatalf("calls %v, err %v", calls, err)
	}
	deltas := p.ToolCallDeltas()
	if len(deltas) != 1 || deltas[0].Function.Name != "f" || deltas[0].Function.Arguments != `{"a":"x"}` {
		t.Fatalf("deltas %+v, want one whole delta", deltas)
	}
	if _, _, _, err := p.Add("more", false); err != nil || p.ToolCallDeltas() != nil {
		t.Fatalf("deltas after a later Add: %+v", p.ToolCallDeltas())
	}
}

func TestQwen35ParserToolCallDeltas(t *testing.T) {
	tools := []api.Tool{tool("python_exec", map[string]api.ToolProperty{"code": {Type: api.PropertyType{"string"}}})}
	input := "Need to compute.</think>\n\n<tool_call>\n<function=python_exec>\n<parameter=code>\nprint(\"hi\")\n</parameter>\n</function>\n</tool_call>"
	for how, chunks := range chunkings(input) {
		t.Run(how, func(t *testing.T) {
			p := ParserForName("qwen3.5").(deltaParser)
			p.Init(tools, nil, nil)
			got := streamChunks(t, p, chunks)
			if len(got.calls) != 1 {
				t.Fatalf("got %d calls", len(got.calls))
			}
			if want := argsJSON(t, got.calls[0]); got.args[0] != want || got.names[0] != "python_exec" {
				t.Fatalf("deltas %q named %q, want %q", got.args[0], got.names[0], want)
			}
			if how == "bytes" && !strings.HasPrefix(got.early[0], `{"code":"print(\"hi\")"`) {
				t.Fatalf("streamed before close: %q", got.early[0])
			}
		})
	}
}
