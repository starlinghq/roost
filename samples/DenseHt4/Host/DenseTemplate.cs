using System.Collections.Immutable;
using System.Text;
using Starlings.Roost.Generation;
using Starlings.Tokenizers;
using Starlings.Weights;

internal sealed class DenseTemplate : IRoostChatTemplate
{
    private readonly GemmaRequests? _media;
    private readonly string _style;
    private readonly string[] _markers;

    internal DenseTemplate(string style, Tokenizer encoder, DenseProfile profile, GemmaRequests? media = null)
    {
        _style = style;
        _media = media;
        _markers = style switch
        {
            "raw" => [],
            "gemma4" when Gemma4Unified.IsGemma(profile.Family) =>
                ["<bos>", "<|turn>", "<|channel>", "<channel|>", "<|image|>", "<|audio|>", "<|video|>",
                    "<|image>", "<image|>", "<|audio>", "<audio|>", "<turn|>"],
            "llama3" => ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
            "chatml" or "qwen3" => ["<|im_start|>", "<|im_end|>"],
            _ => throw new ArgumentException("Expected chatml, qwen3, gemma4 (Unified), llama3 or raw.")
        };
        ReadOnlySpan<int> gemma = [2, 105, 100, 101, GemmaMedia.ImageToken, GemmaMedia.AudioToken,
            GemmaMedia.VideoToken, 255999, 258882, 256000, 258883, 106];
        for (int i = 0; i < _markers.Length; i++)
        {
            string marker = _markers[i];
            if (encoder.TokenToId(marker) is not int id || !encoder.Encode(marker, false).Ids.SequenceEqual([id])
                || (style == "gemma4" && id != gemma[i]) || (marker == _markers[^1] && !profile.StopIds.Contains(id)))
            {
                throw new InvalidDataException($"Template marker {marker} does not match tokenizer or stop IDs.");
            }
        }
    }

    public string Render(IReadOnlyList<RoostChatMessage> messages, ImmutableArray<RoostToolDefinition> tools = default,
        bool enableThinking = false)
    {
        if (enableThinking || !tools.IsDefaultOrEmpty || messages.Any(m =>
            !m.ToolCalls.IsDefaultOrEmpty || m.Role == RoostChatRole.Tool || !string.IsNullOrEmpty(m.ReasoningContent)))
        {
            throw new NotSupportedException("Dense chat does not support tools or thinking channels.");
        }

        if (_style == "raw")
        {
            return messages.Count == 1 && messages[0].Role == RoostChatRole.User ? messages[0].Content :
                throw new NotSupportedException("Raw mode accepts a single user prompt.");
        }

        if (messages.Any(m => _markers.Any(marker => m.Content.Contains(marker, StringComparison.Ordinal))))
        {
            throw new ArgumentException("Reserved message delimiters inside text.", nameof(messages));
        }

        if (_style == "qwen3")
        {
            return Qwen3RoostChatTemplate.Instance.Render(messages);
        }

        if (_style == "gemma4")
        {
            var prompt = new StringBuilder("<bos>");
            bool previousAssistant = false;
            for (int i = 0; i < messages.Count; i++)
            {
                var message = messages[i];
                string role = message.Role switch
                {
                    RoostChatRole.System when i == 0 => "system",
                    RoostChatRole.User => "user",
                    RoostChatRole.Assistant => "model",
                    _ => throw new ArgumentException("Expected a leading system message or a user/model turn.", nameof(messages)),
                };
                if (!(previousAssistant && message.Role == RoostChatRole.Assistant))
                {
                    if (i > 0)
                    {
                        prompt.Append("<turn|>\n");
                    }

                    prompt.Append("<|turn>").Append(role).Append('\n');
                }

                prompt.Append(_media?.Expand(message.Content.Trim()) ?? message.Content.Trim());
                previousAssistant = message.Role == RoostChatRole.Assistant;
            }

            return prompt.Append("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>").ToString();
        }

        bool llama = _style == "llama3";
        string Header(string role) => llama ? $"<|start_header_id|>{role}<|end_header_id|>\n\n" : $"<|im_start|>{role}\n";
        var text = new StringBuilder(llama ? "<|begin_of_text|>" : "");
        foreach (var m in messages)
        {
            var role = m.Role switch
            {
                RoostChatRole.System => "system",
                RoostChatRole.Assistant => "assistant",
                RoostChatRole.User => "user",
                _ => throw new NotSupportedException("Unknown chat role."),
            };
            text.Append(Header(role)).Append(m.Content).Append(llama ? "<|eot_id|>" : "<|im_end|>\n");
        }

        return text.Append(Header("assistant")).ToString();
    }
}
