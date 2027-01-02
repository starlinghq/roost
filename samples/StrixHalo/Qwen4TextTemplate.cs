using System.Collections.Immutable;
using System.Text;
using System.Text.RegularExpressions;
using Starlings.Roost.Generation;

internal sealed partial class Qwen4TextTemplate(MaskDirectory? masks = null) : IRoostChatTemplate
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
        for (int i = 0; i < messages.Count; i++)
        {
            var m = messages[i];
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

            if (masks?.Continuing == true)
            {
                if (messages.Count != 1 || m.Role != RoostChatRole.User)
                {
                    throw new ArgumentException("Expected a single feedback message.", nameof(messages));
                }

                return MaskDirectory.Suffix(m.Content, enableThinking);
            }

            text.Append("<|im_start|>");
            if (m.Role == RoostChatRole.Assistant)
            {
                text.Append("assistant\n<think>").Append(m.ReasoningContent?.Trim()).Append("</think>").Append(m.Content.Trim());
            }
            else
            {
                text.Append(m.Role == RoostChatRole.System ? "system\n" : "user\n").Append(m.Content);
                // A short final reminder helps this checkpoint honor an explicit ban on fences.
                // Only match a standalone instruction at the end of the last user turn.
                if (i == messages.Count - 1 && m.Role == RoostChatRole.User && NoMarkdown().IsMatch(m.Content))
                {
                    text.Append("\nUse the exact format requested. Do not wrap the answer in backticks.");
                }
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

    [GeneratedRegex(@"(?:^|[.!?\n])\s*(?:please\s+)?(?:no|do not use)\s+(?:markdown|code fences|backticks)(?:\s+(?:or|and)\s+(?:commentary|explanation|prose|code fences))?[.!]?\s*\z",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.NonBacktracking)]
    private static partial Regex NoMarkdown();
}
