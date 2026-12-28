// Package opencodego provides OpenCode Zen (Go subscription) integration for
// the LLM gateway.
package opencodego

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path"
	"strings"

	"github.com/enterpilot/gomodel/internal/core"
	"github.com/enterpilot/gomodel/internal/providers"
	"github.com/enterpilot/gomodel/internal/providers/anthropic"
	"github.com/enterpilot/gomodel/internal/providers/deepseek"
	"github.com/enterpilot/gomodel/internal/providers/openai"
)

// defaultBaseURL is the OpenCode Zen "Go" endpoint. Its /chat/completions and
// /models routes are OpenAI-compatible (Bearer auth); its /messages route is
// Anthropic-native (x-api-key auth). Override with OPENCODE_GO_BASE_URL.
const defaultBaseURL = "https://opencode.ai/zen/go/v1"

// messagesModelsEnvVar names a comma-separated override list of model IDs that
// must be routed to the Anthropic-native /messages endpoint. It is a
// shared fallback: a per-instance OPENCODE_GO_<INSTANCE>_MESSAGES_MODELS
// variable wins over it, so two opencode_go instances pointed at different
// dual-shape upstreams can still route differently. Entries
// containing "*" are globs, others match exactly; "none" disables the
// routing.
const messagesModelsEnvVar = "OPENCODE_GO_MESSAGES_MODELS"

// defaultMessagesModels lists the model patterns this adapter routes to the
// Anthropic-native /messages endpoint by default. qwen3.7-max is served only
// there by OpenCode Zen (chat/completions rejects it). The claude-* glob
// covers every Claude generation: upstream may serve some of them on the
// chat shape too (and translates when it does), but the native Messages
// dialect is the documented route for the family and stays correct for
// dual-shape upstreams that refuse Claude on chat. This is a temporary
// hardcoded set; upstream does not yet expose per-model endpoint metadata
// the gateway can trust for routing, so the split is maintained here and
// can be overridden per instance (OPENCODE_GO_<INSTANCE>_MESSAGES_MODELS)
// or process-wide (OPENCODE_GO_MESSAGES_MODELS) until metadata-driven
// routing replaces it.
var defaultMessagesModels = []string{"claude-*", "qwen3.7-max"}

// Registration provides factory registration for the OpenCode Go provider.
// The "opencode_go" type derives OPENCODE_GO_API_KEY, OPENCODE_GO_BASE_URL, and
// OPENCODE_GO_MODELS by convention.
var Registration = providers.Registration{
	Type: "opencode_go",
	New:  New,
	Discovery: providers.DiscoveryConfig{
		DefaultBaseURL: defaultBaseURL,
		// The adapter sets these itself; a configured `headers` entry may
		// not replace them (a wrong anthropic-version breaks /messages,
		// x-opencode-session would shadow the resolved session header).
		ReservedHeaders: []string{"anthropic-version", "anthropic-beta", sessionHeader, clientHeader, "User-Agent"},
	},
}

// messagesProvider is the subset of the Anthropic provider OpenCode Go reuses
// to translate canonical chat requests onto the Anthropic-native /messages
// endpoint.
type messagesProvider interface {
	ChatCompletion(context.Context, *core.ChatRequest) (*core.ChatResponse, error)
	StreamChatCompletion(context.Context, *core.ChatRequest) (io.ReadCloser, error)
}

// Provider implements the core.Provider interface for OpenCode Go.
//
// OpenCode Zen exposes two upstream dialects behind one base URL: OpenAI-style
// /chat/completions (most models) and Anthropic-style /messages (a few models
// rejected by /chat/completions). The embedded ChatCompatible handles the
// former; chat requests for models in messagesModels are delegated to an
// Anthropic provider pinned to the same base URL, mirroring how GoModel already
// serves /v1/messages for native Anthropic. Both paths normalize to the
// canonical OpenAI-shaped response, so callers see one consistent surface.
type Provider struct {
	*openai.ChatCompatible
	messages       messagesProvider
	messagesModels []string
	// headers yields the session/client identification headers (session.go).
	// Typed requests receive them through the ChatCompatible and Anthropic
	// hooks; Passthrough merges them under the caller's opaque headers.
	headers func(context.Context) http.Header
	// defaultEffort is the effort injected into requests that set none.
	defaultEffort string
}

var _ core.Provider = (*Provider)(nil)

// New creates a new OpenCode Go provider.
func New(cfg providers.ProviderConfig, opts providers.ProviderOptions) core.Provider {
	baseURL := providers.ResolveBaseURL(cfg.BaseURL, defaultBaseURL)
	headers := requestHeaders(loadSessionHeaderEnabled(), cfg.SessionHeader)
	defaultEffort := loadDefaultReasoningEffort()
	chat := openai.NewChatCompatible(cfg.APIKey, opts, compatibleConfig(baseURL, headers, defaultEffort))
	// opts carries the shared keyring, so the /messages client rotates in step
	// with the chat client above rather than pinning the primary key.
	messages := anthropic.New(providers.ProviderConfig{APIKey: cfg.APIKey, APIKeys: cfg.APIKeys, BaseURL: baseURL}, opts)
	if native, ok := messages.(*anthropic.Provider); ok {
		native.SetRequestHeaders(headers)
	}
	return &Provider{
		ChatCompatible: chat,
		messages:       messages,
		messagesModels: loadMessagesModelPatterns(opts.Name),
		headers:        headers,
		defaultEffort:  defaultEffort,
	}
}

// compatibleConfig describes the OpenAI-compatible /chat/completions half of
// the provider. The AdaptChatRequest hook carries OpenCode Zen's reasoning
// quirk (see reasoning.go) plus DeepSeek's rules for DeepSeek models (see
// deepseek.go), and ChatRequestHeaders its session/client identification
// headers (see session.go), so /v1/responses picks them up through
// ResponsesViaChat as well.
func compatibleConfig(baseURL string, headers func(context.Context) http.Header, defaultEffort string) openai.CompatibleProviderConfig {
	return openai.CompatibleProviderConfig{
		ProviderName:       "opencode_go",
		BaseURL:            baseURL,
		AdaptChatRequest:   chatRequestAdapter(defaultEffort, deepseek.LoadJSONSchemaMode()),
		ChatRequestHeaders: chatRequestHeaders(headers),
	}
}

// loadMessagesModelPatterns resolves the /messages pattern list for one
// provider instance. Precedence: a per-instance variable
// OPENCODE_GO_<INSTANCE>_MESSAGES_MODELS (instance name uppercased, "-"
// folded to "_") wins; the shared OPENCODE_GO_MESSAGES_MODELS is the
// fallback; unset or empty-parsed values keep the adapter default, so a
// malformed value can never silently disable routing. "none"
// (case-insensitive) disables routing for that instance. A glob that does
// not compile is dropped with a warning instead of silently never
// matching.
func loadMessagesModelPatterns(instanceName string) []string {
	for _, key := range messagesModelsEnvKeys(instanceName) {
		raw := strings.TrimSpace(os.Getenv(key))
		if raw == "" {
			continue
		}
		if strings.EqualFold(raw, "none") {
			return []string{}
		}
		if patterns := cleanModelPatterns(strings.Split(raw, ",")); len(patterns) > 0 {
			return patterns
		}
		// Set but empty-parsed (","): keep looking is wrong here — the
		// operator clearly set the variable; fall through to the default
		// rather than the shared fallback so a typo cannot silently
		// widen another instance's list.
		return append([]string(nil), defaultMessagesModels...)
	}
	return append([]string(nil), defaultMessagesModels...)
}

// messagesModelsEnvKeys lists the variables loadMessagesModelPatterns
// consults for one instance, most specific first. Instances created from
// suffixed env vars are named "<type>-<suffix>" by the factory, so one
// leading OPENCODE_GO_ token is stripped before deriving the suffix
// variable; without that the documented variable would double the type
// prefix and silently never match.
func messagesModelsEnvKeys(instanceName string) []string {
	keys := []string{messagesModelsEnvVar}
	name := strings.TrimSpace(strings.ToUpper(instanceName))
	name = strings.ReplaceAll(name, "-", "_")
	name = strings.TrimPrefix(name, "OPENCODE_GO_")
	if name != "" {
		keys = append([]string{"OPENCODE_GO_" + name + "_MESSAGES_MODELS"}, keys...)
	}
	return keys
}

// cleanModelPatterns trims entries, drops blanks, and drops globs that do
// not compile (path.Match error) with a warning: a broken pattern that
// silently never matches would route its models to /chat/completions and
// surface as an upstream 400 far from the typo that caused it.
func cleanModelPatterns(entries []string) []string {
	out := make([]string, 0, len(entries))
	for _, e := range entries {
		e = strings.TrimSpace(e)
		if e == "" {
			continue
		}
		if strings.Contains(e, "*") {
			if _, err := path.Match(e, ""); err != nil {
				slog.Warn("ignoring invalid messages model glob", "pattern", e)
				continue
			}
		}
		out = append(out, e)
	}
	return out
}

// usesMessages reports whether a model must be served through the Anthropic
// /messages endpoint. Patterns match the full model id first, so a
// namespaced entry such as "vendor/model-x" works; the bare id (after the
// last "/") is tried second, tolerating an "opencode_go/" provider prefix
// on the request. An entry containing "*" is a glob; any other entry must
// match exactly.
func (p *Provider) usesMessages(model string) bool {
	candidates := []string{model}
	// Strip only the known provider prefix ("opencode_go/"), never every
	// slash segment: a namespaced entry such as "vendor/model-x" must be
	// able to match the full id first, and "opencode_go/vendor/model-x"
	// must still resolve to it.
	if stripped, ok := strings.CutPrefix(model, "opencode_go/"); ok {
		candidates = append(candidates, stripped)
	}
	// Bare id last, for entries written without any namespace.
	if i := strings.LastIndex(model, "/"); i >= 0 {
		candidates = append(candidates, model[i+1:])
	}
	for _, candidate := range candidates {
		for _, pattern := range p.messagesModels {
			if !strings.Contains(pattern, "*") {
				if pattern == candidate {
					return true
				}
				continue
			}
			if ok, err := path.Match(pattern, candidate); err == nil && ok {
				return true
			}
		}
	}
	return false
}

// ChatCompletion routes Anthropic-only models to /messages and everything else
// to /chat/completions.
func (p *Provider) ChatCompletion(ctx context.Context, req *core.ChatRequest) (*core.ChatResponse, error) {
	if req != nil && p.usesMessages(req.Model) {
		return p.messages.ChatCompletion(ctx, req)
	}
	return p.ChatCompatible.ChatCompletion(ctx, withinEffortCeiling(ctx, req, p.defaultEffort))
}

// StreamChatCompletion mirrors ChatCompletion's per-model endpoint routing.
func (p *Provider) StreamChatCompletion(ctx context.Context, req *core.ChatRequest) (io.ReadCloser, error) {
	if req != nil && p.usesMessages(req.Model) {
		return p.messages.StreamChatCompletion(ctx, req)
	}
	return p.ChatCompatible.StreamChatCompletion(ctx, withinEffortCeiling(ctx, req, p.defaultEffort))
}

// Responses dispatches through this provider's ChatCompletion so /v1/responses
// honors the per-model /messages routing.
func (p *Provider) Responses(ctx context.Context, req *core.ResponsesRequest) (*core.ResponsesResponse, error) {
	return providers.ResponsesViaChat(ctx, p, req, p.ProviderName())
}

// StreamResponses dispatches through this provider's streaming ChatCompletion so
// /v1/responses honors the per-model /messages routing.
func (p *Provider) StreamResponses(ctx context.Context, req *core.ResponsesRequest) (io.ReadCloser, error) {
	return providers.StreamResponsesViaChat(ctx, p, req, p.ProviderName())
}

// Passthrough forwards an opaque request with the identification headers
// filled in wherever the caller did not send its own. Passthrough is opaque
// by contract, so a caller-provided x-opencode-session, x-opencode-client, or
// User-Agent always wins over the gateway's value.
func (p *Provider) Passthrough(ctx context.Context, req *core.PassthroughRequest) (*core.PassthroughResponse, error) {
	if req == nil || p.headers == nil {
		return p.ChatCompatible.Passthrough(ctx, req)
	}
	merged := *req
	merged.Headers = withDefaultHeaders(req.Headers, p.headers(ctx))
	return p.ChatCompatible.Passthrough(ctx, &merged)
}

// withDefaultHeaders returns a copy of headers with every entry of defaults
// added that headers does not already carry. Names are compared
// case-insensitively so a non-canonical caller key still counts as present.
func withDefaultHeaders(headers, defaults http.Header) http.Header {
	merged := headers.Clone()
	if merged == nil {
		merged = make(http.Header, len(defaults))
	}
	for name, values := range defaults {
		if hasHeader(merged, name) {
			continue
		}
		merged[http.CanonicalHeaderKey(name)] = values
	}
	return merged
}

// hasHeader reports whether headers carries a non-empty entry for name under
// any casing of the key.
func hasHeader(headers http.Header, name string) bool {
	for key, values := range headers {
		if strings.EqualFold(key, name) && len(values) > 0 {
			return true
		}
	}
	return false
}

// Embeddings returns an error because OpenCode Go does not expose an embeddings endpoint.
func (p *Provider) Embeddings(_ context.Context, _ *core.EmbeddingRequest) (*core.EmbeddingResponse, error) {
	return nil, core.NewInvalidRequestError("opencode_go does not support embeddings", nil)
}
