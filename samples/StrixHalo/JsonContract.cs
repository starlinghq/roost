using System.Text.Json;

namespace Starlings.Roost.Strix;

/// <summary>A bounded, deliberately small JSON Schema subset for the Strix text profile.</summary>
internal sealed class JsonContract
{
    internal static readonly JsonDocumentOptions Options = new() { AllowDuplicateProperties = false };
    private readonly JsonElement _schema;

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
            !spec.TryGetProperty("schema", out _schema))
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

        var schema = _schema.GetRawText();
        if (schema.Length > 16384 || !ValidSchema(_schema, 0))
        {
            throw new JsonException();
        }

        Instruction = "JSON Schema: " + schema + "\nUse the exact format requested. Do not wrap the answer in backticks.";
    }

    internal string Instruction { get; }

    private static bool ValidSchema(JsonElement schema, int depth)
    {
        if (depth > 12 || schema.ValueKind != JsonValueKind.Object ||
            !schema.TryGetProperty("type", out var t) ||
            t.GetString() is not ("object" or "array" or "string" or "integer" or "number" or "boolean" or "null"))
        {
            return false;
        }

        int min = 0, max = int.MaxValue;
        foreach (var field in schema.EnumerateObject())
        {
            var value = field.Value;
            bool valid = field.Name switch
            {
                "type" => true,
                "title" or "description" => value.ValueKind == JsonValueKind.String,
                "enum" => value.ValueKind == JsonValueKind.Array && value.GetArrayLength() is > 0 and <= 128 &&
                    value.EnumerateArray().All(item => item.ValueKind is not (JsonValueKind.Array or JsonValueKind.Object)),
                "properties" => t.ValueEquals("object") && value.ValueKind == JsonValueKind.Object &&
                    value.EnumerateObject().All(p => ValidSchema(p.Value, depth + 1)),
                "required" => t.ValueEquals("object") && value.ValueKind == JsonValueKind.Array &&
                    value.EnumerateArray().All(item => item.ValueKind == JsonValueKind.String) &&
                    value.EnumerateArray().Select(item => item.GetString()).Distinct(StringComparer.Ordinal).Count() == value.GetArrayLength(),
                "additionalProperties" => t.ValueEquals("object") && value.ValueKind is JsonValueKind.True or JsonValueKind.False,
                "items" => t.ValueEquals("array") && ValidSchema(value, depth + 1),
                "minItems" => t.ValueEquals("array") && value.TryGetInt32(out min) && min >= 0,
                "maxItems" => t.ValueEquals("array") && value.TryGetInt32(out max) && max >= 0,
                _ => false,
            };
            if (!valid)
            {
                return false;
            }
        }

        return min <= max;
    }

    private static bool Matches(JsonElement schema, JsonElement value)
    {
        if (schema.TryGetProperty("enum", out var list) &&
            !list.EnumerateArray().Any(option => JsonElement.DeepEquals(option, value)))
        {
            return false;
        }

        switch (schema.GetProperty("type").GetString())
        {
            case "object":
                if (value.ValueKind != JsonValueKind.Object ||
                    (schema.TryGetProperty("required", out var required) &&
                    !required.EnumerateArray().All(key => value.TryGetProperty(key.GetString()!, out _))))
                {
                    return false;
                }

                bool extra = !schema.TryGetProperty("additionalProperties", out var more) || more.GetBoolean();
                bool defined = schema.TryGetProperty("properties", out var props);
                return value.EnumerateObject().All(p => defined && props.TryGetProperty(p.Name, out var sub)
                    ? Matches(sub, p.Value) : extra);
            case "array":
                return value.ValueKind == JsonValueKind.Array &&
                    (!schema.TryGetProperty("minItems", out var min) || value.GetArrayLength() >= min.GetInt32()) &&
                    (!schema.TryGetProperty("maxItems", out var max) || value.GetArrayLength() <= max.GetInt32()) &&
                    (!schema.TryGetProperty("items", out var item) || value.EnumerateArray().All(v => Matches(item, v)));
            case "integer":
                return value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out _);
            case "number":
                return value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out double n) && double.IsFinite(n);
            case "string":
                return value.ValueKind == JsonValueKind.String;
            case "boolean":
                return value.ValueKind is JsonValueKind.True or JsonValueKind.False;
            default:
                return value.ValueKind == JsonValueKind.Null;
        }
    }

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

    internal string? Validate(string content)
    {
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
            bool ok = _schema.ValueKind == JsonValueKind.Undefined ? value.ValueKind == JsonValueKind.Object : Matches(_schema, value);
            return ok ? json : null;
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException)
        {
            return null;
        }
    }
}
