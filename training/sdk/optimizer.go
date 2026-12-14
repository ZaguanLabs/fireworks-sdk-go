package sdk

import (
	"fmt"
	"math"

	"github.com/ZaguanLabs/fireworks-sdk-go/training/types"
)

type OptimizerFamily string

const (
	OptimizerAdamW  OptimizerFamily = "adamw"
	OptimizerDiMuon OptimizerFamily = "dimuon"
)

func optimizerFamily(family OptimizerFamily) OptimizerFamily {
	if family == "" {
		return OptimizerAdamW
	}
	return family
}

func validateOptimizer(family OptimizerFamily, forwardOnly bool, rank int, projection *int) error {
	if family == "" {
		return nil
	}
	if family != OptimizerAdamW && family != OptimizerDiMuon {
		return fmt.Errorf("unsupported optimizer %q", family)
	}
	if forwardOnly {
		return fmt.Errorf("forward-only trainers cannot select an optimizer")
	}
	if family == OptimizerDiMuon && (rank <= 0 || projection != nil && *projection != 0) {
		return fmt.Errorf("DiMuon requires LoRA without a projection head")
	}
	return nil
}

func validateTrainerOptimizer(job map[string]any, requested OptimizerFamily) error {
	config, _ := job["trainingConfig"].(map[string]any)
	actual := optimizerFamily(OptimizerFamily(stringFromAny(config["optimizer"])))
	if actual != optimizerFamily(requested) {
		return fmt.Errorf("existing trainer uses optimizer %q, requested %q", actual, optimizerFamily(requested))
	}
	return nil
}

// DimuonParams configures one DiMuon optimizer step.
type DimuonParams = types.DimuonParams

func validateDimuonParams(p *DimuonParams) error {
	if p.Type != nil && *p.Type != string(OptimizerDiMuon) {
		return fmt.Errorf("DiMuon step type must be dimuon")
	}
	if math.IsNaN(p.LearningRate) || math.IsInf(p.LearningRate, 0) || p.LearningRate < 0 {
		return fmt.Errorf("DiMuon learning_rate must be finite and nonnegative")
	}
	if p.Beta1 != nil && (math.IsNaN(*p.Beta1) || *p.Beta1 < 0 || *p.Beta1 >= 1) {
		return fmt.Errorf("DiMuon beta1 must be in [0, 1)")
	}
	if p.GradClipNorm != nil && (math.IsNaN(*p.GradClipNorm) || math.IsInf(*p.GradClipNorm, 0)) {
		return fmt.Errorf("DiMuon grad_clip_norm must be finite")
	}
	_, err := NormalizeGradNormMetricsMode(p.EmitGradNormMetrics)
	return err
}
