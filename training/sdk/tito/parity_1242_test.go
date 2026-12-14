package tito

import (
	"context"
	"errors"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	sdk "github.com/ZaguanLabs/fireworks-sdk-go/training/sdk"
)

type exactJoinRenderer struct{ fakeRenderer }

func (exactJoinRenderer) PrepareIncrementalPrompt(_ ChatRequest, _, _ []map[string]any, checkpoint []int) (*IncrementalPrompt, error) {
	return &IncrementalPrompt{PromptIDs: append(checkpoint, 3), ContractID: "test", JunctionKind: "append"}, nil
}

type lengthThenStopSampler struct{ fakeSampler }

func (s *lengthThenStopSampler) SampleWithPromptTokensResult(ctx context.Context, prompt []int, options ...sdk.SampleOptions) (sdk.SampledRequestResult, error) {
	result, err := s.fakeSampler.SampleWithPromptTokensResult(ctx, prompt, options...)
	if s.calls == 1 {
		result.Completions[0].FinishReason = "length"
	}
	return result, err
}

func Test1242ContinueLengthAndLimitPolicyCalls(t *testing.T) {
	sampler := &lengthThenStopSampler{}
	sidecar, err := NewSidecar(sampler, exactJoinRenderer{}, SidecarOptions{
		MaxContextTokens: 32, MaxOutputTokens: 4, MaxPolicyCalls: 2,
		DefaultDriftPolicy: TrajectoryDriftPolicy{OnTokenDrift: "exact_join", OnLengthTruncation: "continue"},
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if err := sidecar.Start(); err != nil {
		t.Fatal(err)
	}
	defer sidecar.Close(ctx)
	endpoint, err := sidecar.CreateTrajectory("test-length", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	trajectory, err := sidecar.trajectoryFor(endpoint.TrajectoryID)
	if err != nil {
		t.Fatal(err)
	}
	request := ChatRequest{Messages: []map[string]any{{"role": "user", "content": "first"}}}
	if _, err := sidecar.complete(ctx, trajectory, request, "first"); err != nil {
		t.Fatal(err)
	}
	request.Messages = append(request.Messages, map[string]any{"role": "assistant", "content": "answer"}, map[string]any{"role": "user", "content": "continue"})
	if _, err := sidecar.complete(ctx, trajectory, request, "second"); err != nil {
		t.Fatal(err)
	}
	if result, err := sidecar.complete(ctx, trajectory, request, "second"); err != nil || !result.Replayed {
		t.Fatalf("replay did not bypass the policy cap: %+v %v", result, err)
	}
	_, err = sidecar.complete(ctx, trajectory, request, "third")
	var limit *Error
	if !errors.As(err, &limit) || limit.Code != "tito_policy_call_limit" || sampler.calls != 2 {
		t.Fatalf("policy cap did not stop sampling: %v, %d calls", err, sampler.calls)
	}
	artifact, err := sidecar.FinishTrajectory(endpoint.TrajectoryID)
	if err != nil || len(artifact.Segments) != 1 || len(artifact.Segments[0].Turns) != 2 {
		t.Fatalf("expected one segment across length continuation: %+v, %v", artifact, err)
	}
	if got := artifact.Segments[0].Turns[1].ExactPromptIDs; !reflect.DeepEqual(got, []int{1, 2, 91, 3}) {
		t.Fatalf("joined prompt was %v", got)
	}
}

type prefixTestRenderer struct{ inputs []string }

func (r *prefixTestRenderer) EncodePrompt(text string) ([]PromptToken, error) {
	r.inputs = append(r.inputs, text)
	result := make([]PromptToken, 0, len(text))
	for i := range len(text) {
		result = append(result, PromptToken{ID: int(text[i]), Start: i, End: i + 1})
	}
	return result, nil
}

func Test1242PromptBoundaryReusesExactPrefix(t *testing.T) {
	renderer := &prefixTestRenderer{}
	special := map[int]string{int('|'): "|"}
	previous, err := encodePromptPrefix(renderer.EncodePrompt, special, "prefix|old", "contract", nil)
	if err != nil {
		t.Fatal(err)
	}
	next, err := encodePromptPrefix(renderer.EncodePrompt, special, "prefix|new", "contract", previous)
	if err != nil {
		t.Fatal(err)
	}
	if got := renderer.inputs[1]; got != "|new" {
		t.Fatalf("encoded %q instead of the suffix", got)
	}
	want := []int{'p', 'r', 'e', 'f', 'i', 'x', '|', 'n', 'e', 'w'}
	if !reflect.DeepEqual(next.tokens, want) {
		t.Fatalf("got %v, want %v", next.tokens, want)
	}
}

func Test1242PrivateSidecarUnixSocket(t *testing.T) {
	dir := t.TempDir()
	if err := os.Chmod(dir, 0700); err != nil {
		t.Fatal(err)
	}
	socket := filepath.Join(dir, "sidecar.sock")
	sidecar, err := NewSidecar(&fakeSampler{}, fakeRenderer{}, SidecarOptions{MaxContextTokens: 32, MaxOutputTokens: 4})
	if err != nil {
		t.Fatal(err)
	}
	if err := sidecar.StartUnix(socket, 8090); err != nil {
		t.Fatal(err)
	}
	defer sidecar.Close(context.Background())
	endpoint, err := sidecar.CreateTrajectory("local", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if sidecar.Port() != 0 || !strings.HasPrefix(endpoint.OpenAIBaseURL, "http://127.0.0.1:8090/") {
		t.Fatalf("unexpected endpoint %s", endpoint.OpenAIBaseURL)
	}
	transport := &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, "unix", socket)
	}}
	defer transport.CloseIdleConnections()
	req, err := http.NewRequest(http.MethodGet, endpoint.OpenAIBaseURL+"/models", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+endpoint.APIKey)
	resp, err := (&http.Client{Transport: transport}).Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("unexpected response %s", resp.Status)
	}
	if err := sidecar.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Lstat(socket); !os.IsNotExist(err) {
		t.Fatalf("expected socket cleanup, got %v", err)
	}
}
