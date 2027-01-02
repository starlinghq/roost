using System.Collections.Immutable;
using System.Text;
using Starlings.Roost.Generation;
using Starlings.Tokenizers;
using Starlings.Weights;

internal sealed class DenseTemplate : IRoostChatTemplate
{
    private readonly string _style;
    private readonly string[] _markers;

    internal DenseTemplate(string style, Tokenizer encoder, DenseProfile profile)
    {
        _style = style;
        _markers = style switch
        {
            "raw" => [],
            "llama3" => ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
            "chatml" or "qwen3" => ["<|im_start|>", "<|im_end|>"],
            _ => throw new ArgumentException("Expected chatml, qwen3, llama3 or raw.")
        };
        foreach (string marker in _markers)
        {
            if (encoder.TokenToId(marker) is not int id || !encoder.Encode(marker, false).Ids.SequenceEqual([id])
                || (marker == _markers[^1] && !profile.StopIds.Contains(id)))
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
            throw new NotSupportedException("Dense HT4 chat supports plain text only.");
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
