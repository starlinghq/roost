using System.Globalization;
using System.Text.Json;

namespace Starlings.Roost.Strix;

/// <summary>Paths name schema fields or array indices. Never echo generated values or unknown keys.</summary>
internal readonly record struct JsonIssue(string Path, string Rule)
{
    internal static string Child(string path, string name) =>
        path + "/" + name.Replace("~", "~0", StringComparison.Ordinal).Replace("/", "~1", StringComparison.Ordinal);
}

/// <summary>Validate the supported vocabulary before generation, including unused definitions and all alternatives.</summary>
internal sealed class SchemaRules(JsonElement root)
{
    private const int MaxDepth = 12;
    private const string RefPrefix = "#/$defs/";
    private readonly JsonElement _definitions = root.ValueKind == JsonValueKind.Object &&
        root.TryGetProperty("$defs", out var defs) ? defs : default;

    internal JsonIssue? Check()
    {
        int remaining = 2048;
        return Check(root, "", 0, ref remaining);
    }

    private bool Resolve(JsonElement reference, out JsonElement target)
    {
        target = default;
        if (_definitions.ValueKind != JsonValueKind.Object || reference.ValueKind != JsonValueKind.String ||
            reference.GetString() is not { } text || !text.StartsWith(RefPrefix, StringComparison.Ordinal))
        {
            return false;
        }

        string name = text[RefPrefix.Length..];
        return name.Length > 0 && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '_' or '-' or '.') &&
            _definitions.TryGetProperty(name, out target);
    }

    // A type can also be the nullable pair ["null", T] in either order.
    private static string? ReadType(JsonElement type)
    {
        if (type.ValueKind == JsonValueKind.Array && type.GetArrayLength() == 2 &&
            type[0].ValueKind == JsonValueKind.String && type[1].ValueKind == JsonValueKind.String &&
            type[0].ValueEquals("null") != type[1].ValueEquals("null"))
        {
            type = type[0].ValueEquals("null") ? type[1] : type[0];
        }

        return type.ValueKind == JsonValueKind.String ? type.GetString() : null;
    }

    private JsonIssue? Check(JsonElement node, string path, int depth, ref int remaining)
    {
        if (depth > MaxDepth || --remaining < 0)
        {
            return new(path, "complexity");
        }

        if (node.ValueKind != JsonValueKind.Object)
        {
            return new(path, "schema");
        }

        bool typed = node.TryGetProperty("type", out var type);
        bool reference = node.TryGetProperty("$ref", out _);
        bool alternatives = node.TryGetProperty("anyOf", out _);
        string? kind = ReadType(type);
        if (typed && kind is not ("object" or "array" or "integer" or "number" or "string" or "boolean" or "null"))
        {
            return new(JsonIssue.Child(path, "type"), "type");
        }

        if (!typed && !reference && !alternatives && !node.TryGetProperty("const", out _) && !node.TryGetProperty("enum", out _))
        {
            return new(path, "type");
        }

        int min = 0, max = int.MaxValue;
        foreach (var field in node.EnumerateObject())
        {
            var value = field.Value;
            string at = JsonIssue.Child(path, field.Name);
            var invalid = new JsonIssue(at, field.Name);
            switch (field.Name)
            {
                case "title" or "description" when value.ValueKind == JsonValueKind.String:
                case "default":
                case "type":
                case "const" when Scalar(value):
                case "enum" when value.ValueKind == JsonValueKind.Array && value.GetArrayLength() is > 0 and <= 128 &&
                    value.EnumerateArray().All(Scalar):
                    break;
                case "$ref":
                    if (!Resolve(value, out var target))
                    {
                        return invalid;
                    }

                    // Count every expansion, including cycles. No network or filesystem resolution.
                    if (Check(target, value.GetString()![1..], depth + 1, ref remaining) is { } problem)
                    {
                        return problem;
                    }

                    break;
                case "$defs" when depth == 0 && value.ValueKind == JsonValueKind.Object:
                case "properties" when kind == "object" && value.ValueKind == JsonValueKind.Object:
                    foreach (var p in value.EnumerateObject())
                    {
                        if (Check(p.Value, JsonIssue.Child(at, p.Name), depth + 1, ref remaining) is { } child)
                        {
                            return child;
                        }
                    }

                    break;
                case "anyOf":
                case "prefixItems" when kind == "array":
                    if (value.ValueKind != JsonValueKind.Array || value.GetArrayLength() is < 1 or > 128)
                    {
                        return invalid;
                    }

                    for (int i = 0; i < value.GetArrayLength(); ++i)
                    {
                        if (Check(value[i], at + "/" + i.ToString(CultureInfo.InvariantCulture), depth + 1, ref remaining) is { } child)
                        {
                            return child;
                        }
                    }

                    break;
                case "required" when kind == "object" && value.ValueKind == JsonValueKind.Array &&
                    value.EnumerateArray().All(item => item.ValueKind == JsonValueKind.String) &&
                    value.EnumerateArray().Select(item => item.GetString()).Distinct(StringComparer.Ordinal).Count() == value.GetArrayLength():
                case "uniqueItems" when kind == "array" && value.ValueKind is JsonValueKind.True or JsonValueKind.False:
                    break;
                case "additionalProperties" when kind == "object":
                case "items" when kind == "array":
                    if (value.ValueKind is not (JsonValueKind.True or JsonValueKind.False) &&
                        Check(value, at, depth + 1, ref remaining) is { } nested)
                    {
                        return nested;
                    }

                    break;
                case "minItems" when kind == "array":
                case "minLength" when kind == "string":
                case "minProperties" when kind == "object":
                    if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out min) || min < 0)
                    {
                        return invalid;
                    }

                    break;
                case "maxItems" when kind == "array":
                case "maxLength" when kind == "string":
                case "maxProperties" when kind == "object":
                    if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out max) || max < 0)
                    {
                        return invalid;
                    }

                    break;
                case "minimum" or "exclusiveMinimum" or "maximum" or "exclusiveMaximum" when kind is "number" or "integer":
                    if (value.ValueKind != JsonValueKind.Number || !Numeric.TryRead(value, out _))
                    {
                        return invalid;
                    }

                    break;
                default:
                    return invalid;
            }
        }

        return min <= max ? null : new(path, "range");
    }

    private static bool Scalar(JsonElement value) => value.ValueKind is not (JsonValueKind.Array or JsonValueKind.Object);

    internal JsonIssue? Validate(JsonElement value)
    {
        int remaining = 131072;
        return Match(root, value, "", ref remaining);
    }

    private JsonIssue? Match(JsonElement node, JsonElement value, string path, ref int remaining)
    {
        if (--remaining < 0)
        {
            return new(path, "complexity");
        }

        if (node.ValueKind == JsonValueKind.True)
        {
            return null;
        }

        if (node.TryGetProperty("$ref", out var reference))
        {
            if (!Resolve(reference, out var target))
            {
                return new(path, "$ref");
            }

            if (Match(target, value, path, ref remaining) is { } failure)
            {
                return failure;
            }
        }

        if (node.TryGetProperty("anyOf", out var alternatives))
        {
            bool valid = false;
            foreach (var branch in alternatives.EnumerateArray())
            {
                if (Match(branch, value, path, ref remaining) is null)
                {
                    valid = true;
                    break;
                }

                if (remaining < 0)
                {
                    return new(path, "complexity");
                }
            }

            if (!valid)
            {
                return new(path, "anyOf");
            }
        }

        if (node.TryGetProperty("const", out var constant) && !JsonElement.DeepEquals(constant, value))
        {
            return new(path, "const");
        }

        if (node.TryGetProperty("enum", out var list) && !list.EnumerateArray().Any(option => JsonElement.DeepEquals(option, value)))
        {
            return new(path, "enum");
        }

        if (!node.TryGetProperty("type", out var type) ||
            (type.ValueKind == JsonValueKind.Array && value.ValueKind == JsonValueKind.Null))
        {
            return null;
        }

        switch (ReadType(type))
        {
            case "object" when value.ValueKind == JsonValueKind.Object:
                return MatchObject(node, value, path, ref remaining);
            case "array" when value.ValueKind == JsonValueKind.Array:
                return MatchArray(node, value, path, ref remaining);
            case "integer" when value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out _):
            case "number" when value.ValueKind == JsonValueKind.Number:
                return Bounds(node, value, path);
            case "string" when value.ValueKind == JsonValueKind.String:
                return Size(node, value.GetString()!.EnumerateRunes().Count(), path, "minLength", "maxLength");
            case "boolean" when value.ValueKind is JsonValueKind.True or JsonValueKind.False:
            case "null" when value.ValueKind == JsonValueKind.Null:
                return null;
            default:
                return new(path, "type");
        }
    }

    private static JsonIssue? Size(JsonElement node, int size, string path, string lower, string upper)
    {
        if (node.TryGetProperty(lower, out var min) && size < min.GetInt32())
        {
            return new(path, lower);
        }

        return node.TryGetProperty(upper, out var max) && size > max.GetInt32() ? new(path, upper) : null;
    }

    private JsonIssue? MatchObject(JsonElement node, JsonElement value, string path, ref int remaining)
    {
        if (node.TryGetProperty("required", out var required))
        {
            foreach (var key in required.EnumerateArray())
            {
                if (!value.TryGetProperty(key.GetString()!, out _))
                {
                    return new(JsonIssue.Child(path, key.GetString()!), "required");
                }
            }
        }

        bool defined = node.TryGetProperty("properties", out var properties);
        bool specified = node.TryGetProperty("additionalProperties", out var extra);
        int count = 0;
        foreach (var item in value.EnumerateObject())
        {
            ++count;
            if (defined && properties.TryGetProperty(item.Name, out var field))
            {
                if (Match(field, item.Value, JsonIssue.Child(path, item.Name), ref remaining) is { } failure)
                {
                    return failure;
                }
            }
            else if (specified)
            {
                if (extra.ValueKind == JsonValueKind.False)
                {
                    return new(path, "additionalProperties");
                }

                // Hide generated keys, but never turn a resource limit into a
                // correctable output error. Strict mode would retry the latter.
                if (Match(extra, item.Value, path, ref remaining) is { } problem)
                {
                    return new(path, problem.Rule == "complexity" ? problem.Rule : "additionalProperties");
                }
            }
        }

        return Size(node, count, path, "minProperties", "maxProperties");
    }

    private JsonIssue? MatchArray(JsonElement node, JsonElement value, string path, ref int remaining)
    {
        if (Size(node, value.GetArrayLength(), path, "minItems", "maxItems") is { } invalid)
        {
            return invalid;
        }

        int count = node.TryGetProperty("prefixItems", out var prefix) ? prefix.GetArrayLength() : 0;
        bool tail = node.TryGetProperty("items", out var items);
        var seen = node.TryGetProperty("uniqueItems", out var unique) && unique.GetBoolean()
            ? new HashSet<JsonElement>(JsonValues.Instance) : null;
        int i = 0;
        foreach (var item in value.EnumerateArray())
        {
            string at = path + "/" + i.ToString(CultureInfo.InvariantCulture);
            if (seen is not null && !seen.Add(item))
            {
                return new(at, "uniqueItems");
            }

            if (i < count || tail)
            {
                var rule = i < count ? prefix[i] : items;
                if (rule.ValueKind == JsonValueKind.False)
                {
                    return new(at, "items");
                }

                if (Match(rule, item, at, ref remaining) is { } failure)
                {
                    return failure;
                }
            }

            ++i;
        }

        return null;
    }

    // Avoid comparing through binary64. For example, 9007199254740993
    // must not satisfy a maximum of 9007199254740992.
    private readonly record struct Numeric(int Sign, long Order, string Digits)
    {
        internal static bool TryRead(JsonElement value, out Numeric number)
        {
            string text = value.GetRawText();
            int split = text.AsSpan().IndexOfAny('e', 'E');
            int exponent = 0;
            if (split >= 0)
            {
                if (!int.TryParse(text.AsSpan(split + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out exponent))
                {
                    number = default;
                    return false;
                }

                text = text[..split];
            }

            bool negative = text[0] == '-';
            string magnitude = negative ? text[1..] : text;
            int point = magnitude.IndexOf('.');
            int decimals = point < 0 ? 0 : magnitude.Length - point - 1;
            string digits = magnitude.Replace(".", "", StringComparison.Ordinal).TrimStart('0');
            number = digits.Length == 0 ? new(0, 0, "") :
                new(negative ? -1 : 1, (long)exponent - decimals + digits.Length, digits.TrimEnd('0'));
            return true;
        }

        internal int Compare(Numeric other)
        {
            if (Sign != other.Sign)
            {
                return Sign.CompareTo(other.Sign);
            }

            int order = Order.CompareTo(other.Order);
            return Sign * (order != 0 ? order : string.CompareOrdinal(Digits, other.Digits));
        }
    }

    private static JsonIssue? Bounds(JsonElement node, JsonElement value, string path)
    {
        foreach (var bound in node.EnumerateObject())
        {
            if (bound.Name is not ("minimum" or "maximum" or "exclusiveMinimum" or "exclusiveMaximum"))
            {
                continue;
            }

            if (!Numeric.TryRead(value, out var actual) || !Numeric.TryRead(bound.Value, out var limit))
            {
                return new(path, bound.Name);
            }

            int comparison = actual.Compare(limit);
            if (bound.Name switch
            {
                "minimum" => comparison < 0,
                "maximum" => comparison > 0,
                "exclusiveMinimum" => comparison <= 0,
                _ => comparison >= 0,
            })
            {
                return new(path, bound.Name);
            }
        }

        return null;
    }

    // Hash object fields independently of order. Resolve collisions with
    // exact JSON equality, including equivalent decimal representations.
    private sealed class JsonValues : IEqualityComparer<JsonElement>
    {
        internal static readonly JsonValues Instance = new();

        public bool Equals(JsonElement x, JsonElement y) => JsonElement.DeepEquals(x, y);

        public int GetHashCode(JsonElement obj)
        {
            switch (obj.ValueKind)
            {
                case JsonValueKind.Object:
                    int fields = 0;
                    foreach (var field in obj.EnumerateObject())
                    {
                        fields ^= HashCode.Combine(field.Name, GetHashCode(field.Value));
                    }

                    return fields;
                case JsonValueKind.Array:
                    var hash = new HashCode();
                    foreach (var item in obj.EnumerateArray())
                    {
                        hash.Add(GetHashCode(item));
                    }

                    return hash.ToHashCode();
                case JsonValueKind.Number:
                    return obj.GetDouble().GetHashCode();
                case JsonValueKind.String:
                    return StringComparer.Ordinal.GetHashCode(obj.GetString()!);
                default:
                    return (int)obj.ValueKind;
            }
        }
    }
}
