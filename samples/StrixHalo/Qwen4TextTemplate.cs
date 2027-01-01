using System.Collections.Immutable;
using System.Text;
using Starlings.Roost.Generation;

internal sealed class Qwen4TextTemplate : IRoostChatTemplate
{
    public string Render(IReadOnlyList<RoostChatMessage> messages, ImmutableArray<RoostToolDefinition> tools = default,
        bool enableThinking = false)
    {
        if (!tools.IsDefaultOrEmpty)
        {
            throw new NotSupportedException("The experimental Strix profile accepts text conversations only.");
        }

        string effort = enableThinking ? "low" : "off";
        var text = new StringBuilder("<|im_start|>system\nReasoning effort is set to ");
        text.Append(effort).Append(".<|im_end|>\n");
        foreach (var m in messages)
        {
            if (!m.ToolCalls.IsDefaultOrEmpty || m.Role == RoostChatRole.Tool)
            {
                throw new NotSupportedException("No tool calls in this profile.");
            }

            // This template returns a single string to the tokenizer. Reject message framing
            // inside text until the tokenizer accepts an ordinary-text segment separately.
            foreach (string part in new[] { m.Content, m.ReasoningContent ?? "" })
            {
                if (part.Contains("<|im_start|>", StringComparison.Ordinal) || part.Contains("<|im_end|>", StringComparison.Ordinal))
                {
                    throw new ArgumentException("Reserved Qwen message delimiters inside text.", nameof(messages));
                }
            }

            text.Append("<|im_start|>");
            if (m.Role == RoostChatRole.Assistant)
            {
                text.Append("assistant\n<think>").Append(m.ReasoningContent?.Trim()).Append("</think>").Append(m.Content.Trim());
            }
            else
            {
                text.Append(m.Role == RoostChatRole.System ? "system\n" : "user\n").Append(m.Content);
            }

            text.Append("<|im_end|>\n");
        }

        text.Append("<|im_start|>assistant\n<think>");
        if (!enableThinking)
        {
            text.Append("</think>");
        }

        return text.ToString();
    }
}
