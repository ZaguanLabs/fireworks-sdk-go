package sdk

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"strings"
	"sync"
)

type TrainingTier string

const (
	TrainingTierFree        TrainingTier = "free"
	TrainingTierPaid        TrainingTier = "paid"
	TrainingTierEnv                      = "FIREWORKS_TRAINING_TIER"
	TrainingTierHeader                   = "Fireworks-Training-Tier"
	FreeTierRateLimited                  = "FREE_TIER_RATE_LIMITED"
	FreeTierRateLimitNotice              = "Free tier rate limit hit. Retrying. Paid runs have higher limits."
)

type rateLimitNotice struct{ once sync.Once }

func (n *rateLimitNotice) observe(status int, headers http.Header, data []byte) {
	if n == nil || status != http.StatusTooManyRequests {
		return
	}
	if headers.Get("Fireworks-Rejection-Reason") != FreeTierRateLimited {
		if reason, _ := parseTrainingErrorInfo(data); reason != FreeTierRateLimited {
			return
		}
	}
	n.once.Do(func() { slog.Warn(FreeTierRateLimitNotice) })
}

func (tier TrainingTier) validate() error {
	if tier != "" && tier != TrainingTierFree && tier != TrainingTierPaid {
		return fmt.Errorf("training tier must be free or paid, got %q", tier)
	}
	return nil
}

func defaultTrainingTier(base string, headers map[string]string) (TrainingTier, error) {
	if !isServerlessGatewayURL(base) {
		return "", nil
	}
	for name := range headers {
		if strings.EqualFold(name, TrainingTierHeader) {
			return "", fmt.Errorf("set TrainingTier or %s instead of passing %s directly", TrainingTierEnv, TrainingTierHeader)
		}
	}
	tier := TrainingTier(os.Getenv(TrainingTierEnv))
	return tier, tier.validate()
}

// FreeTierError is a non-retryable refusal from the training tier policy.
type FreeTierError struct{ *TrainingAPIError }

func (e *FreeTierError) Unwrap() error { return e.TrainingAPIError }

func IsFreeTierReason(reason string) bool {
	return reason != FreeTierRateLimited && (strings.HasPrefix(reason, "FREE_TIER_") || strings.HasPrefix(reason, "TRAINING_TIER_") || reason == "PAYMENT_METHOD_REQUIRED")
}

// Preserve the existing ParseTrainingAPIError return type for callers inspecting fields.
func (e *TrainingAPIError) As(target any) bool {
	if dest, ok := target.(**FreeTierError); ok && IsFreeTierReason(e.Reason) {
		*dest = &FreeTierError{e}
		return true
	}
	return false
}

func tierRefusal(data []byte, status int) *FreeTierError {
	reason, metadata := parseTrainingErrorInfo(data)
	if reason == "" {
		var body struct {
			ErrorClass string `json:"error_class"`
			Error      *struct {
				ErrorClass string `json:"error_class"`
			} `json:"error"`
		}
		if json.Unmarshal(data, &body) == nil {
			if body.Error != nil {
				body.ErrorClass = body.Error.ErrorClass
			}
			reason = strings.ToUpper(body.ErrorClass)
		}
	}
	if !IsFreeTierReason(reason) {
		return nil
	}
	return &FreeTierError{&TrainingAPIError{Message: ParseAPIErrorBody(data), StatusCode: status, Reason: reason, Metadata: metadata, LifecycleStatus: parseLifecycleStatus(data)}}
}
