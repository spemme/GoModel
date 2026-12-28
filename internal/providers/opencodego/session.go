package opencodego

import (
	"context"
	"log/slog"
	"net/http"
	"os"
	"strconv"
	"strings"

	"github.com/enterpilot/gomodel/internal/core"
	"github.com/enterpilot/gomodel/internal/session"
	"github.com/enterpilot/gomodel/internal/version"
)

const (
	// sessionHeader is the header OpenCode Zen uses to route every request of
	// one conversation to the same upstream so its prompt cache stays warm.
	// Upstream documents it as required for third-party clients.
	sessionHeader = "x-opencode-session"
	// clientHeader identifies the calling tool to OpenCode Zen. Upstream asks
	// clients to identify themselves instead of using generic user agents.
	clientHeader = "x-opencode-client"
	// defaultClient is sent when the inbound request carries no client name.
	defaultClient = "gomodel"
)

// sessionHeaderEnvVar toggles forwarding of x-opencode-session. It defaults to
// enabled; set it to false to leave the header out.
const sessionHeaderEnvVar = "OPENCODE_GO_SESSION_HEADER"

// loadSessionHeaderEnabled reports whether x-opencode-session should be sent,
// honoring OPENCODE_GO_SESSION_HEADER. Unset, empty, or unparsable values keep
// the default of true.
func loadSessionHeaderEnabled() bool {
	raw, configured := os.LookupEnv(sessionHeaderEnvVar)
	if !configured || strings.TrimSpace(raw) == "" {
		return true
	}
	enabled, err := strconv.ParseBool(strings.TrimSpace(raw))
	if err != nil {
		slog.Warn("invalid OpenCode Go session header flag; using default",
			"env", sessionHeaderEnvVar,
			"value", raw,
			"default", true)
		return true
	}
	return enabled
}

// requestHeaders returns the per-request identification headers OpenCode Zen
// expects from a gateway: the session header (when enabled and a session is
// known), x-opencode-client, and a non-generic User-Agent. The same set is
// applied on both the /chat/completions and /messages paths. headerName is
// the configured session_header setting; empty keeps the adapter default.
func requestHeaders(sessionEnabled bool, headerName string) func(context.Context) http.Header {
	if headerName == "" {
		headerName = sessionHeader
	}
	userAgent := "gomodel/" + version.Version
	return func(ctx context.Context) http.Header {
		headers := make(http.Header, 3)
		headers.Set("User-Agent", userAgent)
		client := inboundHeader(ctx, clientHeader)
		if client == "" {
			client = defaultClient
		}
		headers.Set(clientHeader, client)
		if sessionEnabled {
			if id := sessionID(ctx, headerName); id != "" {
				headers.Set(headerName, id)
			}
		}
		return headers
	}
}

// chatRequestHeaders adapts requestHeaders to the ChatRequestHeaders hook
// signature of the OpenAI-compatible provider.
func chatRequestHeaders(fn func(context.Context) http.Header) func(context.Context, *core.ChatRequest) http.Header {
	return func(ctx context.Context, _ *core.ChatRequest) http.Header {
		return fn(ctx)
	}
}

// sessionID resolves the value for the session header named headerName. A
// client that already speaks the upstream's dialect sends that header and
// its value is forwarded verbatim; otherwise the session id GoModel detected
// (X-Session-Id, Claude Code's session, a body field, or the content-derived
// auto id) stands in, so any coding agent gets cache affinity for free.
// Values outside printable ASCII or longer than 256 characters are dropped,
// falling through to the next source instead of producing an upstream 400.
// The context fallback is suppressed when a stripped (do-not-pass) source
// header carried a usable value, so an operator's strip order is honoured.
func sessionID(ctx context.Context, headerName string) string {
	// inboundHeader already applies the usableSessionID filter.
	if id := inboundHeader(ctx, headerName); id != "" {
		return id
	}
	detected := usableSessionID(core.SessionIDFromContext(ctx))
	if detected == "" {
		return ""
	}
	for _, name := range sessionSourceHeaders {
		if blockedUpstreamHeader(ctx, name) && rawInboundHeader(ctx, name) != "" {
			return ""
		}
	}
	return detected
}

// sessionSourceHeaders are the header names the session detector can derive
// an id from, taken from the detector registry itself so the guard cannot
// drift from the built-in rules. A do-not-pass mark on any of these, while
// it carries a usable value, suppresses the detected fallback above.
// Operator-configured session.headers rules are not in this set: the
// detector's effective rule list is not carried on the request context, so
// a stripped custom source header can still resurrect through the detected
// fallback. That residual is fail-closed for the built-ins only.
var sessionSourceHeaders = session.BuiltinHeaderNames()

// blockedUpstreamHeader reports whether the captured inbound request marks
// name do-not-pass, so the context fallback must not resurrect a value the
// operator already ordered stripped.
func blockedUpstreamHeader(ctx context.Context, name string) bool {
	_, blocked := core.TaggingStripHeadersFromContext(ctx)[http.CanonicalHeaderKey(name)]
	return blocked
}

// rawInboundHeader returns the first usable value of name in the captured
// snapshot without the do-not-pass filter: the guard above needs the value
// the detector saw, including stripped ones, to decide whether the detected
// id came from that header.
func rawInboundHeader(ctx context.Context, name string) string {
	snapshot := core.GetRequestSnapshot(ctx)
	if snapshot == nil {
		return ""
	}
	for key, values := range snapshot.HeadersView() {
		if !strings.EqualFold(key, name) {
			continue
		}
		for _, value := range values {
			value = strings.TrimSpace(value)
			if value != "" && !strings.ContainsAny(value, "\r\n") && usableSessionID(value) != "" {
				return value
			}
		}
	}
	return ""
}

// maxSessionIDLen bounds a forwarded session id. It is the limit Command
// Code documents ("any printable ASCII text up to 256 characters") and a
// safe cap for the OpenCode Zen default as well.
const maxSessionIDLen = 256

// usableSessionID reports whether id is printable ASCII of at most 256
// characters. A value outside that set is dropped, falling through to the
// next source.
func usableSessionID(id string) string {
	if len(id) > maxSessionIDLen {
		return ""
	}
	for _, r := range id {
		if r < 0x20 || r > 0x7e {
			return ""
		}
	}
	return id
}

// inboundHeader returns the first usable value of name on the captured
// inbound request, or "" when absent. Headers an operator marked do-not-pass
// (tagging strip set) are never read back upstream, values carrying line
// breaks are ignored so a client cannot inject headers, and a value
// sessionID would reject (overlong or non-printable) does not shadow a later
// usable duplicate.
func inboundHeader(ctx context.Context, name string) string {
	snapshot := core.GetRequestSnapshot(ctx)
	if snapshot == nil {
		return ""
	}
	strip := core.TaggingStripHeadersFromContext(ctx)
	for key, values := range snapshot.HeadersView() {
		if !strings.EqualFold(key, name) {
			continue
		}
		if _, blocked := strip[http.CanonicalHeaderKey(key)]; blocked {
			continue
		}
		for _, value := range values {
			value = strings.TrimSpace(value)
			if value != "" && !strings.ContainsAny(value, "\r\n") && usableSessionID(value) != "" {
				return value
			}
		}
	}
	return ""
}
