using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Starlings.Roost.Strix;

internal static class SchemaChecks
{
    internal static async Task RunAsync()
    {
        const string Nested = """
            {"$defs":{"Location":{"type":"object","properties":{
                "a/b~c":{"type":"integer","minimum":1,"maximum":9007199254740992}},
                "required":["a/b~c"],"additionalProperties":false}},
             "type":"array","items":{"$ref":"#/$defs/Location"},"minItems":1,"uniqueItems":true}
            """;
        Check(Nested, """[{"a/b~c":1}]""");
        Check(Nested, """[{"a/b~c":9007199254740993}]""", "maximum", "/0/a~1b~0c");
        Check(Nested, """[{"a/b~c":0}]""", "minimum", "/0/a~1b~0c");
        Check(Nested, """[{}]""", "required", "/0/a~1b~0c");
        Check(Nested, """[{"a/b~c":1,"private":0}]""", "additionalProperties", "/0");
        const string Score = """{"type":"number","exclusiveMinimum":-0.01,"exclusiveMaximum":1.25}""";
        Check(Score, "-1e-2", "exclusiveMinimum");
        Check(Score, "-0.0099999999999999999999");
        Check(Score, "1.2499999999999999999999");
        Check(Score, "125e-2", "exclusiveMaximum");
        Check(Score, "-0.0");
        const string Names = """{"type":["string","null"],"minLength":1,"maxLength":1,"default":null}""";
        Check(Names, "null");
        Check(Names, "\"🚀\"");
        Check(Names, "\"\"", "minLength");
        Check(Names, "\"🚀x\"", "maxLength");
        Check(Names, "false", "type");
        const string Map = """{"type":"object","minProperties":1,"maxProperties":1,"additionalProperties":{"type":"boolean"}}""";
        Check(Map, """{"key":false}""");
        Check(Map, """{"generated":"secret"}""", "additionalProperties");
        Check(Map, "{}", "minProperties");
        Check(Map, """{"a":true,"b":true}""", "maxProperties");
        // Each valid integer reaches the last of 128 alternatives. A long
        // sequence exhausts the validation budget inside the dynamic map.
        string branches = string.Concat(Enumerable.Repeat("""{"type":"null"},""", 127)) + """{"type":"integer"}""";
        string expensive = """{"type":"object","additionalProperties":{"type":"array","items":{"anyOf":[""" +
            branches + "]}}}";
        Check(expensive, """{"generated":[1]}""");
        Check(expensive, """{"generated":[""" + string.Join(',', Enumerable.Repeat(1, 1024)) + "]}", "complexity");
        const string Tuple = """{"type":"array","prefixItems":[{"const":"id"},{"anyOf":[{"type":"null"},{"enum":["A","B"]}]}],"items":false}""";
        Check(Tuple, """["id","A"]""");
        Check(Tuple, """["id",null]""");
        Check(Tuple, """["wrong","A"]""", "const", "/0");
        Check(Tuple, """["id",false]""", "anyOf", "/1");
        Check(Tuple, """["id",null,0]""", "items", "/2");
        const string Unique = """{"type":"array","uniqueItems":true}""";
        Check(Unique, """[{"a":[1],"b":true},{"b":true,"a":[1.0]}]""", "uniqueItems", "/1");
        Check(Unique, """[1,true,"1",null,[1,2],[2,1],9007199254740992,9007199254740993]""");
        Check(Unique, "[1,1e0]", "uniqueItems", "/1");

        foreach (string schema in new[]
        {
            """{"type":"string","minLength":2,"maxLength":1}""",
            """{"type":"object","additionalProperties":{"type":"string","pattern":"x"}}""",
            """{"type":"integer","exclusiveMaximum":true}""",
            """{"type":"number","maximum":"1"}""",
            """{"type":"array","uniqueItems":1}""",
            """{"type":["string","number"]}""",
            """{"anyOf":[]}""",
            """{"anyOf":[{"type":"boolean"},{"type":"object","unknown":true}]}""",
            """{"type":"object","$defs":{"unused":{"type":"typo"}}}""",
            """{"$ref":"#/$defs/Unknown"}""",
            """{"$ref":"file:///tmp/other.json"}""",
            """{"$defs":{"Cycle":{"$ref":"#/$defs/Cycle"}},"$ref":"#/$defs/Cycle"}""",
        })
        {
            using var doc = JsonDocument.Parse(schema);
            Require(new SchemaRules(doc.RootElement).Check() is not null);
        }

        await RetryAsync(stream: true);
        await RetryAsync(stream: false);
        await RetryAsync(stream: false, accepted: false);
        await RetryAsync(stream: false, strict: false);
        await RetryAsync(stream: true, limit: 32);
        await RetryAsync(stream: true, truncated: true);
        await RetryAsync(stream: true, promptTokens: 16300);
        Console.WriteLine("PASS schema constraints, error paths and bounded regeneration");
    }

    private static void Require(bool condition)
    {
        if (!condition)
        {
            throw new InvalidDataException("Schema check failed.");
        }
    }

    private static void Check(string schema, string content, string? rule = null, string path = "")
    {
        using var doc = JsonDocument.Parse(schema);
        using var result = JsonDocument.Parse(content);
        var rules = new SchemaRules(doc.RootElement);
        Require(rules.Check() is null);
        var issue = rules.Validate(result.RootElement);
        Require(issue == (rule is null ? null : new JsonIssue(path, rule)));
    }

    private static async Task RetryAsync(bool stream, bool accepted = true, bool strict = true,
        int limit = 96, bool truncated = false, int promptTokens = 50)
    {
        var request = JsonNode.Parse("""
            {"messages":[{"role":"user","content":"report"}],"response_format":{"type":"json_schema","json_schema":{
              "name":"report","schema":{"type":"object","properties":{"count":{"type":"integer"}},"required":["count"]}}}}
            """)!;
        string key = stream ? "max_completion_tokens" : "max_tokens";
        request["response_format"]!["json_schema"]!["strict"] = strict;
        request[key] = limit;
        if (stream)
        {
            request["stream"] = true;
            request["stream_options"] = new JsonObject { ["include_usage"] = true };
        }

        var context = new DefaultHttpContext();
        context.Request.Method = "POST";
        context.Request.Path = "/v1/chat/completions";
        using var input = new MemoryStream(Encoding.UTF8.GetBytes(request.ToJsonString()));
        context.Request.Body = input;
        context.Request.ContentLength = input.Length;
        using var output = new MemoryStream();
        context.Response.Body = output;
        int attempts = 0;
        await StructuredChat.HandleAsync(context, async ctx =>
        {
            ++attempts;
            var body = JsonNode.Parse(ctx.Request.Body)!;
            Require(body[key]!.GetValue<int>() == (attempts == 1 ? limit : limit - 24));
            string prompt = body["messages"]![0]!["content"]!.GetValue<string>();
            Require(!prompt.Contains("rejected", StringComparison.Ordinal));
            Require(prompt.Contains("Check the type constraint.", StringComparison.Ordinal) == (attempts == 2));
            bool ok = attempts == 2 && accepted;
            var reply = JsonNode.Parse("""
                {"id":"id","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant"}}]}
                """)!;
            reply["choices"]![0]!["message"]!["content"] = ok ? """{"count":3}""" : """{"count":"rejected text"}""";
            reply["choices"]![0]!["message"]!["reasoning_content"] = ok ? "final" : "rejected thought";
            reply["choices"]![0]!["finish_reason"] = truncated ? "length" : "stop";
            int tokens = promptTokens + attempts;
            reply["usage"] = new JsonObject { ["completion_tokens"] = 24, ["prompt_tokens"] = tokens, ["total_tokens"] = tokens + 24 };
            await ctx.Response.WriteAsync(reply.ToJsonString());
            Require(output.Length == 0);
        });

        Require(context.Request.Body == input && context.Request.ContentLength == input.Length);
        string text = Encoding.UTF8.GetString(output.ToArray());
        Require(!text.Contains("rejected", StringComparison.Ordinal));
        bool retry = strict && !truncated && limit == 96 && promptTokens == 50;
        Require(attempts == (retry ? 2 : 1));
        if (!accepted || !retry)
        {
            var error = JsonNode.Parse(text)!["error"]!;
            Require(context.Response.StatusCode == 422 && error["attempts"]!.GetValue<int>() == attempts);
            Require(truncated || (error["output_path"]!.GetValue<string>() == "/count" && error["keyword"]!.GetValue<string>() == "type"));
            return;
        }

        Require(context.Response.StatusCode == 200);
        string[] events = text.Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
        Require(!stream || (events.Length == 4 && events[^1] == "data: [DONE]"));
        var usage = JsonNode.Parse(stream ? events[2][6..] : text)!["usage"]!;
        Require(usage["prompt_tokens"]!.GetValue<int>() == 103 && usage["completion_tokens"]!.GetValue<int>() == 48 &&
            usage["total_tokens"]!.GetValue<int>() == 151 && usage["validation_retries"]!.GetValue<int>() == 1);
    }
}
