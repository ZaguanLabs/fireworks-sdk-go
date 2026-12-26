package sdk

import (
	"fmt"
	"strings"
)

const TokenizerModelRequiredMessage = "get_tokenizer() requires a tokenizer_model. FireTitan does not resolve tokenizers server-side; pass tokenizer_model to from_firetitan_config()/install_tinker_service_client()."

func ResolveTokenizerModel(tokenizerModel string) (string, error) {
	tokenizerModel = strings.TrimSpace(tokenizerModel)
	if tokenizerModel == "" {
		return "", fmt.Errorf("%s", TokenizerModelRequiredMessage)
	}
	return tokenizerModel, nil
}

// IsCodeFreeModelName recognizes exact model and renderer identifiers. The Go
// loaders always use local tokenizer implementations and never execute model code.
func IsCodeFreeModelName(name string) bool {
	name = strings.TrimRight(strings.ToLower(strings.TrimSpace(name)), "/")
	switch name {
	case "deepseek_v4", "deepseek_v41", "deepseek_v41_text", "deepseek_v4.1", "deepseek_v4.1_text", "deepseek_v41_flash",
		"deepseek-ai/deepseek-v4-flash", "deepseek-ai/deepseek-v4-flash-0731", "deepseek-ai/deepseek-v4-pro", "deepseek-ai/deepseek-v4-pro-0813",
		"sgl-project/deepseek-v4-flash-fp8", "sgl-project/deepseek-v4-pro-fp8", "accounts/fireworks/models/deepseek-v4-flash",
		"accounts/fireworks/models/deepseek-v4-flash-0731", "accounts/fireworks/models/deepseek-v4-pro", "accounts/fireworks/models/deepseek-v4-flash-fp8", "accounts/fireworks/models/deepseek-v4-pro-fp8",
		"deepseek-ai/deepseek-v4.1-flash", "accounts/fireworks/models/deepseek-v41-flash", "accounts/fireworks/models/deepseek-v4.1-flash", "accounts/fireworks/models/deepseek-v4p1-flash",
		"glm_moe_dsa", "glm5_next", "glm5_next_text", "zai-org/glm-5", "zai-org/glm-5-fp8", "zai-org/glm-5.3", "zai-org/glm-5.3-bf16", "zai-org/glm-5.3-flash", "zai-org/glm-5.3-flash-bf16",
		"accounts/fireworks/models/glm-5", "accounts/fireworks/models/glm-5p3", "accounts/fireworks/models/glm-5p3-flash", "glm5_release",
		"glm53_flash_low", "glm53_flash_high", "glm53_flash_max", "glm53_flash_preserve_thinking_low", "glm53_flash_preserve_thinking_high", "glm53_flash_preserve_thinking_max":
		return true
	}
	for _, base := range []string{"glm5", "glm53", "glm53_flash"} {
		if name == base || name == base+"_interleaved" || name == base+"_preserve_thinking" {
			return true
		}
	}
	for _, suffix := range []string{"-1017", "-1214"} {
		if name == "deepseek-ai/deepseek-v4.1-flash"+suffix || name == "accounts/fireworks/models/deepseek-v4p1-flash"+suffix || name == "accounts/fireworks/models/deepseek-v41-flash"+suffix || name == "accounts/fireworks/models/deepseek-v4.1-flash"+suffix {
			return true
		}
	}
	return false
}
