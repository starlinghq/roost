using System.Buffers.Binary;
using System.Text;
using System.Text.Json.Nodes;
using Starlings.Roost.Strix;

internal static class FeedbackChecks
{
    internal static async Task RunAsync()
    {
        var clock = new TestClock();
        using var masks = new MaskDirectory { CountTokens = s => s.Length, Clock = clock };
        ulong id = 100;
        const string Model = "test-model";

        async Task<JsonObject> RequestAsync(JsonNode? flag, int status, bool stale = false, string model = Model,
            bool stream = false, string prompt = "correct this", bool thinking = false)
        {
            var request = new JsonObject
            {
                ["model"] = model, ["max_completion_tokens"] = 16000, ["stream"] = stream,
                ["chat_template_kwargs"] = new JsonObject { ["enable_thinking"] = thinking },
                ["response_format"] = new JsonObject { ["type"] = "json_object" },
                ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = prompt }),
            };
            if (flag is not null)
            {
                request["roost_feedback"] = flag;
            }

            var context = new DefaultHttpContext();
            context.Request.Method = "POST";
            context.Request.Path = "/v1/chat/completions";
            using var input = new MemoryStream(Encoding.UTF8.GetBytes(request.ToJsonString()));
            context.Request.Body = input;
            using var output = new MemoryStream();
            context.Response.Body = output;
            bool called = false;
            await StructuredChat.HandleAsync(context, async ctx =>
            {
                called = true;
                bool continuation = flag?.GetValueKind() == System.Text.Json.JsonValueKind.String;
                var body = JsonNode.Parse(ctx.Request.Body)!.AsObject();
                Require(!body.ContainsKey("roost_feedback") && masks.Continuing == continuation);
                masks.Register(++id);
                string path = Qwen4Assets.GrammarFile(masks.Root, id);
                byte[] header = File.ReadAllBytes(path);
                if (continuation)
                {
                    Require(header.Length == 1 + Qwen4Assets.FeedbackBytes && header[1] == Qwen4Assets.FeedbackMarker);
                    Require(BinaryPrimitives.ReadUInt64LittleEndian(header.AsSpan(2)) == id - 1);
                    Require(BinaryPrimitives.ReadInt32LittleEndian(header.AsSpan(10)) == 501);
                    string suffix = MaskDirectory.Suffix(body["messages"]![0]!["content"]!.GetValue<string>(), thinking);
                    Require(body["max_completion_tokens"]!.GetValue<int>() == 16384 - 501 - suffix.Length);
                    Require(suffix.Contains("effort is set to low", StringComparison.Ordinal) == thinking);
                }

                File.WriteAllBytes(path, [stale ? Qwen4Assets.StaleFeedback : Qwen4Assets.JsonMask]);
                ctx.Response.StatusCode = stale ? 500 : 200;
                await ctx.Response.WriteAsync("""
                    {"usage":{"prompt_tokens":499,"completion_tokens":3,"total_tokens":502},
                    "choices":[{"finish_reason":"stop","message":{"content":"{}"}}]}
                    """);
            }, masks);
            Require(context.Response.StatusCode == status && called == (status == 200 || stale));
            Require(!masks.Continuing && !Directory.EnumerateFiles(masks.Root).Any());
            return JsonNode.Parse(output.ToArray())!.AsObject();
        }

        async Task<string> StartAsync() => (await RequestAsync(true, 200))["roost_feedback"]!.GetValue<string>();
        Require(!(await RequestAsync(null, 200)).ContainsKey("roost_feedback"));
        Require(!(await RequestAsync(false, 200)).ContainsKey("roost_feedback"));
        await RequestAsync(true, 400, stream: true);
        string first = await StartAsync();
        await RequestAsync("unknown", 409);
        await RequestAsync(first, 409, model: "another-model");
        var reply = await RequestAsync(first, 200, thinking: true);
        Require(!reply.ContainsKey("roost_feedback"));
        var usage = reply["usage"]!;
        Require(usage["total_tokens"]!.GetValue<int>() == 1003 && usage["prompt_tokens"]!.GetValue<int>() == 1000 &&
            usage["prompt_tokens_details"]!["cached_tokens"]!.GetValue<int>() == 501);
        await RequestAsync(first, 409);
        await RequestAsync(await StartAsync(), 409, stale: true);
        await RequestAsync(await StartAsync(), 400, prompt: new string('x', 16000));
        string expired = await StartAsync();
        clock.Now += clock.TimestampFrequency * 60;
        await RequestAsync(expired, 409);
        string displaced = await StartAsync();
        masks.Register(++id);
        await RequestAsync(displaced, 409);
        string race = await StartAsync();
        var claims = await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => Task.Run(() => masks.Claim(race, Model))));
        Require(claims.Count(t => t is not null) == 1);
        Console.WriteLine("PASS opt-in feedback, usage, expiry, context limit and concurrent claims");
    }

    private sealed class TestClock : TimeProvider
    {
        internal long Now { get; set; }
        public override long GetTimestamp() => Now;
    }

    private static void Require(bool ok)
    {
        if (!ok)
        {
            throw new InvalidDataException("Feedback check failed.");
        }
    }
}
