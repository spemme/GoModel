// Package opencodego provides OpenCode Zen (Go subscription) integration for
// the LLM gateway.
package opencodego

import (
	"context"
	"io"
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
// must be routed to the Anthropic-native /messages endpoint.
const messagesModelsEnvVar = "OPENCODE_GO_MESSAGES_MODELS"

// defaultMessagesModels lists the model IDs OpenCode Zen serves ONLY on its
// Anthropic-native /messages endpoint — /chat/completions rejects them with
// "not supported for format oa-compat". This is a temporary hardcoded set;
// upstream does not yet expose per-model endpoint metadata, so the split is
// maintained here and can be overridden with OPENCODE_GO_MESSAGES_MODELS until
// metadata-driven routing replaces it.
var defaultMessagesModels = []string{"qwen3.7-max"}

// Registration provides factory registration for the OpenCode Go provider.
// The "opencode_go" type derives OPENCODE_GO_API_KEY, OPENCODE_GO_BASE_URL, and
// OPENCODE_GO_MODELS by convention.
var Registration = providers.Registration{
	Type: "opencode_go",
	New:  New,
	Discovery: providers.DiscoveryConfig{
		DefaultBaseURL: defaultBaseURL,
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
		messagesModels: loadMessagesModelPatterns(cfg.MessagesModels),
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

// loadMessagesModelPatterns resolves the /messages pattern list. Precedence:
// an explicit provider messages_models list wins; an empty parsed override
// (unset, blank, or entries that are all empty such as ",") falls back to
// the adapter default, so a malformed env value can never silently disable
// routing; otherwise OPENCODE_GO_MESSAGES_MODELS overrides the default. A
// nil list (the field unset) keeps the adapter default. An entry is a glob
// when it contains "*", otherwise an exact model id.
func loadMessagesModelPatterns(configured []string) []string {
	if configured != nil {
		patterns := cleanModelPatterns(configured)
		if len(patterns) > 0 || len(configured) == 0 {
			return patterns
		}
	}
	if override := strings.TrimSpace(os.Getenv(messagesModelsEnvVar)); override != "" {
		if patterns := cleanModelPatterns(strings.Split(override, ",")); len(patterns) > 0 {
			return patterns
		}
	}
	return append([]string(nil), defaultMessagesModels...)
}

// cleanModelPatterns trims entries and drops blanks. An unbalanced "[" is
// kept only as an exact entry: it never matches as a glob, so routing the
// model to /messages on a typo would hide behind a silent no-op.
func cleanModelPatterns(entries []string) []string {
	out := make([]string, 0, len(entries))
	for _, e := range entries {
		e = strings.TrimSpace(e)
		if e != "" {
			out = append(out, e)
		}
	}
	return out
}

// usesMessages reports whether a model must be served through the Anthropic
// /messages endpoint. It matches on the bare model ID, tolerating an
// "opencode_go/" provider prefix. An entry containing "*" is a glob;
// any other entry must match the bare id exactly.
func (p *Provider) usesMessages(model string) bool {
	if i := strings.LastIndex(model, "/"); i >= 0 {
		model = model[i+1:]
	}
	for _, pattern := range p.messagesModels {
		if !strings.Contains(pattern, "*") {
			if pattern == model {
				return true
			}
			continue
		}
		if ok, err := path.Match(pattern, model); err == nil && ok {
			return true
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
