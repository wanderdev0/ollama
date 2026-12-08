package version

// Version is set at build time with -ldflags "-X github.com/ollama/ollama/version.Version=...".
// The slop fork's builds stamp it as <upstream tag>-slop+<fork commit>.llama.<llama.cpp commit>,
// so a client that sees only this string (Open WebUI's /ollama/api/version passes nothing else
// through) can still tell which build it is talking to.
var Version string = "0.0.0"

// ForkCommit and LlamaCpp are the slop fork's build stamp, set with -ldflags -X like Version.
// ForkCommit is this repository's commit (with "-dirty" when built from a modified tree);
// LlamaCpp is the engine's tag from LLAMA_CPP_VERSION and the commit it names. Empty in a
// build that did not set them.
var (
	ForkCommit string
	LlamaCpp   string
)
