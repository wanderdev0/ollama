package parsers

import (
	"encoding/json"
	"log/slog"
	"reflect"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

// qwenToolStream follows the raw text of the tool call being written and works
// out how much of its arguments' JSON is already certain. Everything it emits is
// a prefix of the JSON of the call parseToolCall returns once the call closes,
// so a client that concatenates the pieces gets that call.
//
// The one exception is a parameter written twice. The final call keeps its first
// position and takes its last value, which is what a JSON parser does with a
// duplicate key, so the repeat streams as one: {"a":"1","b":"2","a":"3"}. The
// pieces then join to the same value as the final call in different bytes.
//
// The final call stays the XML parse. Where that parse rewrites the text in a way
// that is awkward to predict, the stream stops (it is poisoned) and the rest of
// the call goes out as one piece when the call closes:
//   - a \r, which encoding/xml turns into \n;
//   - a <name=value> tag or a function/parameter tag inside a value, which
//     transformToXML turns into an element;
//   - anything other than whitespace between parameters.
type qwenToolStream struct {
	emitted  string // the arguments sent so far
	poisoned bool

	name   string // empty until <function=name> is complete
	tool   *api.Tool
	offset int    // where the raw text after the closed parameters begins
	closed string // the JSON of the closed parameters, from the opening brace
}

var (
	qwenFunctionOpenRegex  = regexp.MustCompile(`^\s*<function=([^>]+)>`)
	qwenParameterOpenRegex = regexp.MustCompile(`^<parameter=([^>]+)>`)
	// prefixes of what qwenTagRegex and qwenXMLTagRegex match
	qwenPartialTagRegex      = regexp.MustCompile(`^<(?:\w*|\w+=[^>]*)$`)
	qwenPartialNameAttrRegex = regexp.MustCompile(`^\s+(?:n(?:a(?:m(?:e(?:=(?:"[^"]*"?)?)?)?)?)?)?$`)
)

const qwenParameterCloseTag = "</parameter>"

// advanceToolStream emits whatever more of the open call's arguments is certain.
func (p *Qwen3CoderParser) advanceToolStream() {
	s := &p.stream
	if s.poisoned {
		return
	}
	args, poisoned := s.update(p.acc.String(), p.tools)
	if poisoned || !strings.HasPrefix(args, s.emitted) {
		s.poisoned = true
		return
	}
	if args == "" || args == s.emitted {
		return
	}
	delta := api.ToolCallDelta{Index: p.callIndex, Function: api.ToolCallDeltaFunction{Arguments: args[len(s.emitted):]}}
	if s.emitted == "" {
		delta.Function.Name = s.name
	}
	s.emitted = args
	p.addToolCallDelta(delta)
}

// finishToolStream emits the rest of a call that has closed and resets the stream
// for the next one. raw is the call's text between the tool call tags.
func (p *Qwen3CoderParser) finishToolStream(toolCall api.ToolCall, raw string) {
	s := p.stream
	p.stream = qwenToolStream{}

	b, err := json.Marshal(toolCall.Function.Arguments)
	if err != nil {
		slog.Warn("qwen tool call arguments do not marshal", "error", err)
		return
	}
	final := string(b)
	if s.emitted != "" && !strings.HasPrefix(final, s.emitted) && s.name == toolCall.Function.Name {
		if rest, ok := s.complete(raw, p.tools, final); ok {
			p.addToolCallDelta(api.ToolCallDelta{Index: toolCall.Function.Index, Function: api.ToolCallDeltaFunction{Arguments: rest}})
			return
		}
	}
	switch {
	case s.emitted == "":
		p.addToolCallDelta(api.ToolCallDelta{Index: toolCall.Function.Index, Function: api.ToolCallDeltaFunction{Name: toolCall.Function.Name, Arguments: final}})
	case !strings.HasPrefix(final, s.emitted) || s.name != toolCall.Function.Name:
		slog.Warn("qwen tool call streamed arguments differ from the final call", "streamed", s.emitted, "final", final, "streamed_name", s.name, "name", toolCall.Function.Name)
	case len(final) > len(s.emitted):
		p.addToolCallDelta(api.ToolCallDelta{Index: toolCall.Function.Index, Function: api.ToolCallDeltaFunction{Arguments: final[len(s.emitted):]}})
	}
}

// complete returns what finishes the streamed arguments of the closed call raw, when
// they are a duplicate-key form of final: the bytes differ and the value does not.
func (s *qwenToolStream) complete(raw string, tools []api.Tool, final string) (string, bool) {
	if s.poisoned {
		return "", false
	}
	args, poisoned := s.update(raw, tools)
	if poisoned || !strings.HasPrefix(args, s.emitted) {
		return "", false
	}
	args += "}"
	var got, want any
	if json.Unmarshal([]byte(args), &got) != nil || json.Unmarshal([]byte(final), &want) != nil || !reflect.DeepEqual(got, want) {
		return "", false
	}
	return args[len(s.emitted):], true
}

// addToolCallDelta appends a delta, merging it into the last one when both are
// for the same call.
func (p *Qwen3CoderParser) addToolCallDelta(d api.ToolCallDelta) {
	if n := len(p.deltas); n > 0 && p.deltas[n-1].Index == d.Index {
		p.deltas[n-1].Function.Arguments += d.Function.Arguments
		return
	}
	p.deltas = append(p.deltas, d)
}

// ToolCallDeltas returns the pieces of tool-call arguments the last Add produced.
func (p *Qwen3CoderParser) ToolCallDeltas() []api.ToolCallDelta {
	return p.deltas
}

// update returns the certain prefix of the arguments' JSON for raw, the text
// after <tool_call> so far, or poisoned when the stream has to stop.
func (s *qwenToolStream) update(raw string, tools []api.Tool) (args string, poisoned bool) {
	if s.name == "" {
		m := qwenFunctionOpenRegex.FindStringSubmatchIndex(raw)
		if m == nil {
			return "", false
		}
		s.name = raw[m[2]:m[3]]
		s.tool = findQwenTool(tools, s.name)
		s.offset = m[1]
		s.closed = "{"
	}

	for {
		rest := raw[s.offset:]
		trimmed := strings.TrimLeftFunc(rest, unicode.IsSpace)
		m := qwenParameterOpenRegex.FindStringSubmatchIndex(trimmed)
		if m == nil {
			waiting := strings.HasPrefix(qwenParameterOpenTag, trimmed) || strings.HasPrefix(trimmed, qwenParameterOpenTag) ||
				strings.HasPrefix(qwenFunctionCloseTag, trimmed) || strings.HasPrefix(trimmed, qwenFunctionCloseTag)
			return s.closed, !waiting
		}
		key := trimmed[m[2]:m[3]]
		sep := ""
		if s.closed != "{" {
			sep = ","
		}
		valueStart := s.offset + len(rest) - len(trimmed) + m[1]
		v := raw[valueStart:]

		end := strings.Index(v, qwenParameterCloseTag)
		certain := end
		if end < 0 {
			certain = qwenTagHoldback(v)
		}
		if qwenValueRewritten(v, certain) {
			return "", true
		}

		paramType := qwenParamType(s.tool, key)
		if end < 0 {
			keyPart, _ := qwenArgumentJSON(key, nil)
			return s.closed + sep + keyPart + qwenOpenValueJSON(key, v[:certain], paramType), false
		}
		keyPart, valuePart := qwenArgumentJSON(key, parseValue(v[:end], paramType))
		s.closed += sep + keyPart + valuePart
		s.offset = valueStart + end + len(qwenParameterCloseTag)
	}
}

const (
	qwenParameterOpenTag = "<parameter="
	qwenFunctionCloseTag = "</function>"
)

// qwenValueRewritten reports whether the XML route would change the first n bytes
// of the value v, which runs on past n to the end of what has been read.
func qwenValueRewritten(v string, n int) bool {
	if strings.ContainsRune(v[:n], '\r') || qwenXMLTagRegex.MatchString(v[:n]) {
		return true
	}
	// a <name=value> match can run on past the closing tag, so search all of v
	for _, loc := range qwenTagRegex.FindAllStringIndex(v, -1) {
		if loc[0] >= n {
			break
		}
		return true
	}
	return false
}

// qwenTagHoldback returns where the tail of an open value that could still turn
// into a tag begins, or len(v) when there is none.
func qwenTagHoldback(v string) int {
	for i := strings.LastIndexByte(v, '>') + 1; i < len(v); i++ {
		if v[i] == '<' && qwenCouldBecomeTag(v[i:]) {
			return i
		}
	}
	return len(v)
}

// qwenCouldBecomeTag reports whether more text could turn tail, which starts with
// '<', into something transformToXML treats as a tag.
func qwenCouldBecomeTag(tail string) bool {
	if qwenPartialTagRegex.MatchString(tail) {
		return true
	}
	rest := strings.TrimPrefix(tail[1:], "/")
	for _, tag := range []string{"function", "parameter"} {
		if strings.HasPrefix(tag, rest) {
			return true
		}
		if after, ok := strings.CutPrefix(rest, tag); ok && qwenPartialNameAttrRegex.MatchString(after) {
			return true
		}
	}
	return false
}

// qwenOpenValueJSON returns the certain start of a value's JSON while the value is
// still being written. Only string values stream; any other type is converted
// once its parameter closes.
func qwenOpenValueJSON(key, v string, paramType api.PropertyType) string {
	if len(paramType) > 1 || len(paramType) == 1 && paramType[0] != "string" {
		return ""
	}
	v = strings.TrimPrefix(v, "\n")
	// parseTypedToolValue turns "null" into nil whatever the type
	if strings.HasPrefix("null\n", strings.ToLower(v)) {
		return ""
	}
	// parseValue drops one trailing newline
	v = strings.TrimSuffix(v, "\n")
	// leave out a rune that has not fully arrived
	for i := 1; i <= utf8.UTFMax && i <= len(v); i++ {
		if utf8.RuneStart(v[len(v)-i]) {
			if !utf8.FullRuneInString(v[len(v)-i:]) {
				v = v[:len(v)-i]
			}
			break
		}
	}
	_, valuePart := qwenArgumentJSON(key, v)
	return strings.TrimSuffix(valuePart, `"`)
}

// qwenArgumentJSON returns a key and its value as they appear in the JSON of a
// call's arguments: `"key":` and the value. Marshalling through the same type as
// the final call keeps the bytes the same.
func qwenArgumentJSON(key string, value any) (keyPart, valuePart string) {
	args := api.NewToolCallFunctionArguments()
	args.Set(key, nil)
	b, _ := json.Marshal(args)
	keyPart = string(b[1 : len(b)-len("null}")])

	args.Set(key, value)
	b, _ = json.Marshal(args)
	return keyPart, string(b[1+len(keyPart) : len(b)-1])
}
