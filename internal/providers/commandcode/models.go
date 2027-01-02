package commandcode

import (
	"context"
	"log/slog"
	"net/http"
	"sync"
	"time"

	"github.com/enterpilot/gomodel/internal/llmclient"
)

// The endpoint paths Command Code publishes in each model's
// "supported_endpoints" member of GET /models.
const (
	chatAPI     = "/chat/completions"
	messagesAPI = "/messages"
)

const (
	// endpointsRefetchInterval bounds how often a request for a model the
	// provider has not seen re-reads /models, so traffic to an unlisted or
	// mistyped model cannot turn into one listing call per request.
	endpointsRefetchInterval = time.Minute
	// endpointsFetchTimeout bounds a refetch made on behalf of a request.
	// The refetch ignores that request's cancellation, so one client
	// hanging up cannot spend the refetch interval on a failed listing.
	endpointsFetchTimeout = 10 * time.Second
)

// modelEndpoints holds the endpoints each model is served on, as
// GET /models reports them in "supported_endpoints". A model the listing
// omits, or a listing that failed, leaves the model unknown: callers fall
// back to the prefix rule there.
type modelEndpoints struct {
	mu        sync.RWMutex
	apis      map[string][]string
	fetchedAt time.Time

	// fetchDone is closed when the in-flight listing fetch finishes; nil
	// when no fetch is running. Concurrent lookups take this channel and
	// wait for the same fetch instead of starting their own.
	fetchDone chan struct{}
}

// set replaces the known endpoints with a fresh listing.
func (r *modelEndpoints) set(apis map[string][]string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.apis = apis
	r.fetchedAt = time.Now()
}

// get returns the endpoints for model without fetching; ok is false when
// the model is not in the cached listing.
func (r *modelEndpoints) get(model string) ([]string, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	apis, ok := r.apis[model]
	return apis, ok
}

// claimFetchLocked reports whether the listing may be refetched now, and if
// so records the attempt, so a failing /models is retried at most once per
// endpointsRefetchInterval. r.mu must be held.
func (r *modelEndpoints) claimFetchLocked() bool {
	if time.Since(r.fetchedAt) < endpointsRefetchInterval {
		return false
	}
	r.fetchedAt = time.Now()
	return true
}

// lookup returns the endpoints for model, reading /models through fetch
// when the model is unknown. A model still unknown after that, because the
// listing omits it or failed, gets nil. One fetch is shared by every
// concurrent caller, and each caller waits on it with its own context: a
// request whose deadline ends returns nil immediately without aborting the
// fetch the other callers are waiting on.
func (r *modelEndpoints) lookup(ctx context.Context, model string, fetch func(context.Context) error) []string {
	if apis, ok := r.get(model); ok {
		return apis
	}
	r.mu.Lock()
	if apis, ok := r.apis[model]; ok {
		r.mu.Unlock()
		return apis
	}
	done := r.fetchDone
	leader := false
	if done == nil && r.claimFetchLocked() {
		done = make(chan struct{})
		r.fetchDone = done
		leader = true
	}
	r.mu.Unlock()
	if done == nil {
		return nil
	}
	if leader {
		go r.fetchListing(ctx, model, done, fetch)
	}
	select {
	case <-done:
		apis, _ := r.get(model)
		return apis
	case <-ctx.Done():
		return nil
	}
}

// fetchListing runs one shared listing fetch, detached from the leader's
// cancellation so a client hanging up cannot spend the refetch interval on
// a failed listing, then releases every caller waiting on done.
func (r *modelEndpoints) fetchListing(ctx context.Context, model string, done chan struct{}, fetch func(context.Context) error) {
	defer close(done)
	// Clear fetchDone unconditionally (defer, so a panic in fetch cannot
	// wedge future lookups on a closed channel); fetchDone is the channel
	// leaders assign before spawning this goroutine, close(done) releases
	// the waiters.
	defer func() {
		r.mu.Lock()
		r.fetchDone = nil
		r.mu.Unlock()
	}()
	fetchCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), endpointsFetchTimeout)
	defer cancel()
	if err := fetch(fetchCtx); err != nil {
		slog.Warn("commandcode model listing failed; falling back to the prefix rule for unknown models",
			"model", model, "error", err)
	}
}

// fetchModelEndpoints refreshes the per-model endpoints from GET /models,
// whose entries carry them in "supported_endpoints".
func (p *Provider) fetchModelEndpoints(ctx context.Context) error {
	var listing struct {
		Data []struct {
			ID                 string   `json:"id"`
			SupportedEndpoints []string `json:"supported_endpoints"`
		} `json:"data"`
	}
	if err := p.Do(llmclient.WithoutCircuitBreaker(ctx), llmclient.Request{Method: http.MethodGet, Endpoint: "/models"}, &listing); err != nil {
		return err
	}
	apis := make(map[string][]string, len(listing.Data))
	for _, entry := range listing.Data {
		if entry.ID == "" {
			continue
		}
		apis[entry.ID] = entry.SupportedEndpoints
	}
	p.endpoints.set(apis)
	slog.Info("commandcode model listing loaded", "models", len(apis))
	return nil
}
