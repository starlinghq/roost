using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

const string Schema = """
    {"type":"json_schema","json_schema":{"name":"changes","strict":true,"schema":{
      "type":"array","minItems":1,"maxItems":1,
      "items":{"type":"object","properties":{"delta":{"type":"integer"},"op":{"type":"string","enum":["add","remove"]}},
      "required":["delta","op"],"additionalProperties":false}}}}
    """;
const string Correct = """[{"delta":12,"op":"add"}]""";

foreach (string value in new[] { Correct, "\n```json\n" + Correct + "\n```\n", "```\r\n" + Correct + "\r\n```" })
{
    var reply = await CheckAsync(Schema, value, 200);
    var message = JsonNode.Parse(reply)!["choices"]![0]!["message"]!;
    Require(message["content"]!.GetValue<string>() == Correct && message["reasoning_content"]!.GetValue<string>() == "private reasoning");
}

foreach (string value in new[]
{
    "[]", "{}", "Here is the result. " + Correct, Correct + "\n" + Correct, Correct + "\nDone",
    "```js\n" + Correct + "\n```", "```json\n" + Correct, "```\n```",
    """[{"delta":1,"op":"add"},{"delta":2,"op":"remove"}]""",
    """[{"delta":12.5,"op":"add"}]""", """[{"delta":12,"op":"edit"}]""",
    """[{"delta":"12","op":"add"}]""", """[{"delta":1,"extra":2,"op":"add"}]""",
    """[{"delta":12,"op":"add","delta":3}]""", """[{"delta":12}]""",
})
{
    await CheckAsync(Schema, value, 422, stream: true);
}

const string ObjectFormat = """{"type":"json_object"}""";
await CheckAsync(ObjectFormat, """{"code":"```json","ok":true}""", 200);
await CheckAsync(ObjectFormat, "[]", 422);
await CheckAsync(ObjectFormat, """{"nested":{"a":1,"\u0061":2}}""", 422);
await CheckAsync(ObjectFormat, """{"bad":"\uD800"}""", 422);
await CheckAsync(ObjectFormat, """{"bad":1e500}""", 422);
await CheckAsync(Schema, Correct, 422, stream: true, finish: "length");
await CheckAsync(Schema.Replace("enum", "pattern", StringComparison.Ordinal), Correct, 400);
await CheckAsync(Schema.Replace("maxItems", "bad", StringComparison.Ordinal), Correct, 400);
await CheckAsync(Schema.Replace("true", "1", StringComparison.Ordinal), Correct, 400);
await CheckAsync("""{"type":"json_object","type":"json_schema"}""", Correct, 400);
await CheckAsync("""{"type":"json_object","extra":false}""", Correct, 400);
await CheckAsync(Schema, "", 429, upstreamError: true);

var events = (await CheckAsync(Schema, "```json\n" + Correct + "\n```", 200, stream: true))
    .Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
Require(events.Length == 4 && events[^1] == "data: [DONE]");
Require(JsonNode.Parse(events[0][6..])!["choices"]![0]!["delta"]!["content"]!.GetValue<string>() == Correct);
Require(JsonNode.Parse(events[1][6..])!["choices"]![0]!["finish_reason"]!.GetValue<string>() == "stop");
Require(JsonNode.Parse(events[2][6..])!["usage"]!["completion_tokens"]!.GetValue<int>() == 47);
Console.WriteLine("PASS structured chat checks");
await SchemaChecks.RunAsync();
if (OperatingSystem.IsLinux())
{
    using var masks = new MaskDirectory();
    async Task BindAsync(ulong id, string? schema)
    {
        using var request = masks.Begin(schema);
        await Task.Yield();
        masks.Register(id);
        string path = Starlings.Roost.Strix.Qwen4Assets.GrammarFile(masks.Root, id);
        Require(request.Mode is null && File.ReadAllText(path) == "\0" + schema);
        using var file = File.OpenHandle(path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete);
        RandomAccess.Write(file, [schema is null ? (byte)2 : (byte)1], 0);
        await Task.Yield();
        Require(request.Mode == (schema is null ? "json" : "schema"));
    }

    await Task.WhenAll(BindAsync(123, Schema), BindAsync(124, null));
    masks.Register(125);
    Require(!Directory.EnumerateFiles(masks.Root).Any());
    Console.WriteLine("PASS concurrent Strix grammar registrations and cleanup");
    await FeedbackChecks.RunAsync();
}

static void Require(bool condition)
{
    if (!condition)
    {
        throw new InvalidDataException("Structured chat check failed.");
    }
}

static async Task<string> CheckAsync(string format, string content, int expected, bool stream = false,
    string finish = "stop", bool upstreamError = false)
{
    string request = """{"messages":[{"role":"user","content":"report"}],"response_format":""" + format +
        (stream ? ""","stream":true,"stream_options":{"include_usage":true}}""" : "}");
    var context = new DefaultHttpContext();
    context.Request.Method = "POST";
    context.Request.Path = "/v1/chat/completions";
    using var input = new MemoryStream(Encoding.UTF8.GetBytes(request));
    context.Request.Body = input;
    using var output = new MemoryStream();
    context.Response.Body = output;
    bool called = false;
    await StructuredChat.HandleAsync(context, async ctx =>
    {
        called = true;
        var body = JsonNode.Parse(ctx.Request.Body)!;
        Require(body["response_format"] == null && body["stream_options"] == null && !body["stream"]!.GetValue<bool>());
        Require(body["messages"]![0]!["content"]!.GetValue<string>().StartsWith("report\n", StringComparison.Ordinal));
        if (upstreamError)
        {
            ctx.Response.StatusCode = 429;
            await ctx.Response.WriteAsync("busy");
            return;
        }

        string response = """
            {"id":"r","model":"check","object":"chat.completion","created":1,"usage":{"completion_tokens":47},
             "choices":[{"index":0,"message":{"role":"assistant","reasoning_content":"private reasoning"}}]}
            """;
        var reply = JsonNode.Parse(response)!;
        reply["choices"]![0]!["message"]!["content"] = content;
        reply["choices"]![0]!["finish_reason"] = finish;
        await ctx.Response.WriteAsync(reply.ToJsonString());
        Require(output.Length == 0);
    });

    Require(context.Response.StatusCode == expected && called == (expected != 400));
    string result = Encoding.UTF8.GetString(output.ToArray());
    if (expected is 400 or 422)
    {
        Require(JsonNode.Parse(result)!["error"] != null && !result.Contains("private reasoning", StringComparison.Ordinal));
    }

    Require(!upstreamError || result == "busy");
    return result;
}
