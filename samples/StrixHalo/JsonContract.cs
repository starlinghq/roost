using System.Text.Json;

namespace Starlings.Roost.Strix;

/// <summary>A bounded, deliberately small JSON Schema subset for the Strix text profile.</summary>
internal sealed class JsonContract
{
    internal static readonly JsonDocumentOptions Options = new() { AllowDuplicateProperties = false };
    private readonly SchemaRules? _rules;

    internal JsonIssue? SchemaIssue { get; }

    internal bool Strict { get; }

    internal string? Schema { get; }

    internal JsonContract(JsonElement format)
    {
        if (format.ValueKind != JsonValueKind.Object || !format.TryGetProperty("type", out var type))
        {
            throw new JsonException();
        }

        if (type.ValueEquals("json_object") && format.EnumerateObject().Count() == 1)
        {
            Instruction = "Return exactly one JSON object. Start with { and end with }. No Markdown or backticks.";
            return;
        }

        if (!type.ValueEquals("json_schema") || format.EnumerateObject().Count() != 2 ||
            !format.TryGetProperty("json_schema", out var spec) || spec.ValueKind != JsonValueKind.Object ||
            !spec.TryGetProperty("name", out var name) || name.GetString() is not { Length: >= 1 and <= 64 } id ||
            id.Any(c => !char.IsAsciiLetterOrDigit(c) && c is not ('_' or '-')) ||
            !spec.TryGetProperty("schema", out var root))
        {
            throw new JsonException();
        }

        foreach (var field in spec.EnumerateObject())
        {
            if (field.Name switch
            {
                "schema" or "name" => false,
                "description" => field.Value.ValueKind != JsonValueKind.String,
                "strict" => field.Value.ValueKind is not (JsonValueKind.True or JsonValueKind.False),
                _ => true,
            })
            {
                throw new JsonException();
            }
        }

        var schema = root.GetRawText();
        if (schema.Length > 16384)
        {
            throw new JsonException();
        }

        Schema = schema;
        _rules = new SchemaRules(root);
        SchemaIssue = _rules.Check();
        Strict = spec.TryGetProperty("strict", out var strict) && strict.GetBoolean();
        Instruction = "JSON Schema: " + schema + "\nUse the exact format requested. Do not wrap the answer in backticks.";
    }

    internal string Instruction { get; }

    // JsonDocument defers decoding strings, even for syntactically valid lone surrogate escapes.
    internal static void CheckUnicode(JsonElement value)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.Object:
                foreach (var p in value.EnumerateObject())
                {
                    _ = p.Name;
                    CheckUnicode(p.Value);
                }

                break;
            case JsonValueKind.Array:
                foreach (var item in value.EnumerateArray())
                {
                    CheckUnicode(item);
                }

                break;
            case JsonValueKind.String:
                _ = value.GetString();
                break;
            case JsonValueKind.Number:
                if (!value.TryGetDouble(out double n) || !double.IsFinite(n))
                {
                    throw new JsonException();
                }

                break;
        }
    }

    internal string? Validate(string content, out JsonIssue? issue)
    {
        issue = new JsonIssue("", "json");
        string json = content.Trim(' ', '\n', '\r', '\t');
        if (json.StartsWith("```", StringComparison.Ordinal) && json.EndsWith("\n```", StringComparison.Ordinal))
        {
            int end = json.IndexOf('\n');
            string marker = json[..end].TrimEnd('\r');
            if (end < json.Length - 4 && (marker == "```" || marker.Equals("```json", StringComparison.OrdinalIgnoreCase)))
            {
                json = json[(end + 1)..^4].Trim(' ', '\n', '\r', '\t');
            }
        }

        try
        {
            using var doc = JsonDocument.Parse(json, Options);
            var value = doc.RootElement;
            CheckUnicode(value);
            issue = _rules is null && value.ValueKind != JsonValueKind.Object
                ? new JsonIssue("", "type") : _rules?.Validate(value);
            return issue is null ? json : null;
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException)
        {
            return null;
        }
    }
}
