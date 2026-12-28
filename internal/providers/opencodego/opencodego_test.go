package opencodego

import (
	"context"
	"io"
	"net/http"
	"testing"

	"github.com/enterpilot/gomodel/internal/core"
	"github.com/enterpilot/gomodel/internal/llmclient"
	"github.com/enterpilot/gomodel/internal/providers"
	"github.com/enterpilot/gomodel/internal/providers/providertest"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newTestProvider builds a provider whose OpenAI-compatible and Anthropic
// /messages paths both point at the same test server.
func newTestProvider(serverURL string, client *http.Client) *Provider {
	return newHTTPTestProvider("sk-opencode", serverURL, client, llmclient.Hooks{})
}

func TestChatCompatibleContract(t *testing.T) {
	providertest.AssertChatCompatible(t, providertest.ChatCompatible{
		Registration:   Registration,
		Type:           "opencode_go",
		DefaultBaseURL: "https://opencode.ai/zen/go/v1",
		New: func(apiKey, baseURL string, client *http.Client, hooks llmclient.Hooks) core.Provider {
			opts := providertest.Options(hooks)
			opts.HTTPClient = client
			return New(providers.ProviderConfig{APIKey: apiKey, BaseURL: baseURL}, opts)
		},
		Embeddings: false,
	})
	providertest.AssertNoNativeSurfaces(t, newTestProvider("", nil))
}

func TestChatCompletion_AnthropicStyleModel_UsesMessages(t *testing.T) {
	server, capture := providertest.JSONServer(t, http.StatusOK, `{
		"id":"msg_opencode",
		"model":"qwen3.7-max",
		"content":[{"type":"text","text":"hello"}],
		"stop_reason":"end_turn",
		"usage":{"input_tokens":5,"output_tokens":2}
	}`)

	resp, err := newTestProvider(server.URL, server.Client()).ChatCompletion(context.Background(), &core.ChatRequest{
		Model:    "qwen3.7-max",
		Messages: []core.Message{{Role: "user", Content: "hi"}},
	})
	require.NoError(t, err)

	req := capture.Last(t)
	assert.Equal(t, "/messages", req.Path)
	assert.Equal(t, "sk-opencode", req.Header.Get("x-api-key"))
	assert.Empty(t, req.Header.Get("Authorization"))
	assert.NotEmpty(t, req.Header.Get("anthropic-version"))
	require.Len(t, resp.Choices, 1)
	assert.Equal(t, "hello", resp.Choices[0].Message.Content)
}

func TestStreamChatCompletion_RoutesByModel(t *testing.T) {
	tests := []struct {
		name     string
		model    string
		wantPath string
	}{
		{"openai-style", "glm-5.1", "/chat/completions"},
		{"anthropic-style", "qwen3.7-max", "/messages"},
		{"prefixed anthropic-style", "opencode_go/qwen3.7-max", "/messages"},
		{"default claude-family", "claude-haiku-5-5", "/messages"},
		{"prefixed default claude-family", "opencode_go/claude-haiku-5-5", "/messages"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server, capture := providertest.SSEServer(t, "data: [DONE]\n\n")

			stream, err := newTestProvider(server.URL, server.Client()).StreamChatCompletion(context.Background(), &core.ChatRequest{
				Model:    tt.model,
				Messages: []core.Message{{Role: "user", Content: "hi"}},
			})
			require.NoError(t, err)

			_, _ = io.Copy(io.Discard, stream)
			_ = stream.Close()
			assert.Equal(t, tt.wantPath, capture.Last(t).Path)
		})
	}
}

func TestMessagesModels_EnvOverride(t *testing.T) {
	t.Setenv(messagesModelsEnvVar, "foo-model, bar-model ")
	p := newTestProvider("", nil)

	assert.True(t, p.usesMessages("foo-model"))
	assert.True(t, p.usesMessages("bar-model"))
	assert.False(t, p.usesMessages("qwen3.7-max"))
	assert.True(t, p.usesMessages("opencode_go/foo-model"))
}

func TestMessagesModels_GlobPatternsViaEnv(t *testing.T) {
	t.Setenv(messagesModelsEnvVar, "claude-*, qwen3.7-max")
	p := newTestProvider("", nil)

	assert.True(t, p.usesMessages("claude-sonnet-5"))
	assert.True(t, p.usesMessages("claude-opus-4-1"))
	assert.True(t, p.usesMessages("opencode_go/claude-haiku-4-5"))
	assert.True(t, p.usesMessages("qwen3.7-max"))
	assert.False(t, p.usesMessages("glm-5.1"))
}

func TestMessagesModels_NoneDisablesRouting(t *testing.T) {
	t.Setenv(messagesModelsEnvVar, "none")
	p := newTestProvider("", nil)

	assert.Empty(t, p.messagesModels, "none must produce an empty pattern list")
	assert.False(t, p.usesMessages("qwen3.7-max"))
	assert.False(t, p.usesMessages("claude-sonnet-5"))
	assert.False(t, p.usesMessages("none"), "the literal none must not become an exact-match pattern")
}

func TestMessagesModels_EmptyOverrideKeepsDefault(t *testing.T) {
	t.Setenv(messagesModelsEnvVar, ",")
	p := newTestProvider("", nil)

	assert.True(t, p.usesMessages("qwen3.7-max"), "an empty parsed override falls back to the default")
}

func TestMessagesModels_BrokenGlobIsDropped(t *testing.T) {
	// "claude-[9*" has an unbalanced character class: path.Match errors.
	t.Setenv(messagesModelsEnvVar, "claude-[9*, glm-5.1")
	p := newTestProvider("", nil)

	assert.Equal(t, []string{"glm-5.1"}, p.messagesModels,
		"a glob that does not compile must be dropped, not kept")
	assert.False(t, p.usesMessages("claude-sonnet-5"))
	assert.True(t, p.usesMessages("glm-5.1"))
}

func TestRegistration_ReservesAdapterHeaders(t *testing.T) {
	factory := providers.NewProviderFactory()
	factory.Add(Registration)

	for _, name := range []string{"x-opencode-session", "x-opencode-client", "anthropic-version", "anthropic-beta", "User-Agent"} {
		err := factory.ValidateHeaders("opencode_go", map[string]string{name: "x"})
		require.Error(t, err, "%s must be reserved for opencode_go", name)
		assert.Contains(t, err.Error(), "is set by GoModel for opencode_go providers")
	}
	require.NoError(t, factory.ValidateHeaders("opencode_go", map[string]string{"x-cmd-zdr": "1"}))
}

func TestMessagesModels_PerInstanceEnvWinsOverShared(t *testing.T) {
	t.Setenv(messagesModelsEnvVar, "env-model")
	t.Setenv("OPENCODE_GO_MY_ZEN_MESSAGES_MODELS", "claude-*")
	// Two instances of the same type with different per-instance lists must
	// not share the process-wide fallback: the suffixed variable wins.
	viaInstance := New(providers.ProviderConfig{
		APIKey: "sk-a", BaseURL: "https://a.invalid/v1",
	}, providers.ProviderOptions{Name: "my-zen"}).(*Provider)
	viaShared := New(providers.ProviderConfig{
		APIKey: "sk-b", BaseURL: "https://b.invalid/v1",
	}, providers.ProviderOptions{Name: "other-zen"}).(*Provider)

	assert.True(t, viaInstance.usesMessages("claude-sonnet-5"))
	assert.False(t, viaInstance.usesMessages("env-model"),
		"the per-instance variable replaces the shared fallback")
	assert.True(t, viaShared.usesMessages("env-model"))
	assert.False(t, viaShared.usesMessages("claude-sonnet-5"))
}

func TestUsesMessages_NamespacedVariants(t *testing.T) {
	t.Setenv(messagesModelsEnvVar, "claude-*, vendor/model-x")
	p := newTestProvider("", nil)

	assert.True(t, p.usesMessages("vendor/model-x"))
	assert.True(t, p.usesMessages("opencode_go/vendor/model-x"))
	assert.True(t, p.usesMessages("claude-sonnet-5"))
	assert.True(t, p.usesMessages("opencode_go/claude-sonnet-5"))
	assert.False(t, p.usesMessages("glm-5.1"))
}

func TestMessagesModels_EnvSuffixInstanceName(t *testing.T) {
	// Instances created from suffixed env vars are named
	// "opencode_go-<suffix>" by the factory; the per-instance variable
	// must still be the documented single-prefix form.
	t.Setenv(messagesModelsEnvVar, "")
	t.Setenv("OPENCODE_GO_MY_ZEN_MESSAGES_MODELS", "claude-*")
	p := New(providers.ProviderConfig{
		APIKey: "sk-a", BaseURL: "https://a.invalid/v1",
	}, providers.ProviderOptions{Name: "opencode_go-my-zen"}).(*Provider)

	assert.Equal(t, []string{"claude-*"}, p.messagesModels)
	assert.True(t, p.usesMessages("claude-sonnet-5"))
}

func TestMessagesModels_DefaultCoversClaudeGlob(t *testing.T) {
	t.Setenv(messagesModelsEnvVar, "")
	p := New(providers.ProviderConfig{
		APIKey: "sk-test", BaseURL: "https://example.invalid/v1",
	}, providers.ProviderOptions{}).(*Provider)

	assert.True(t, p.usesMessages("claude-haiku-5-5"))
	assert.True(t, p.usesMessages("claude-opus-5"))
	assert.True(t, p.usesMessages("qwen3.7-max"))
	assert.False(t, p.usesMessages("glm-5.1"))
}
