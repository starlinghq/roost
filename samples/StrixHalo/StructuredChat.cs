using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;
using Starlings.Roost.Strix;

/// <summary>Validate the complete chat message before any JSON content reaches the caller.</summary>
internal static class StructuredChat
{
    internal static async Task HandleAsync(HttpContext context, RequestDelegate next, MaskDirectory? masks = null)
    {
        var request = context.Request;
        if (!HttpMethods.IsPost(request.Method) ||
            !string.Equals(request.Path.Value?.TrimEnd('/'), "/v1/chat/completions", StringComparison.OrdinalIgnoreCase))
        {
            await next(context);
            return;
        }

        // All other formats, including ordinary streaming, go through the original handler.
        request.EnableBuffering(bufferThreshold: 128 * 1024);
        var ct = context.RequestAborted;
        JsonDocument document;
        try
        {
            document = await JsonDocument.ParseAsync(request.Body, JsonContract.Options, ct);
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException)
        {
            await ErrorAsync(context, 400, "invalid_request", "Expected valid JSON without duplicate keys.", null);
            return;
        }
        finally
        {
            request.Body.Position = 0;
        }

        using (document)
        {
            if (document.RootElement.ValueKind != JsonValueKind.Object ||
                !document.RootElement.TryGetProperty("response_format", out var format) || format.ValueKind == JsonValueKind.Null)
            {
                await next(context);
                return;
            }

            JsonObject? body;
            JsonContract? contract;
            string? feedbackModel = null;
            MaskDirectory.Ticket? parent = null;
            bool stream = false, usage = false;
            try
            {
                JsonContract.CheckUnicode(document.RootElement);
                if (format.ValueKind == JsonValueKind.Object && format.TryGetProperty("type", out var type) &&
                    type.ValueKind == JsonValueKind.String && type.ValueEquals("text"))
                {
                    body = null;
                    contract = null;
                }
                else
                {
                    contract = new JsonContract(format);
                    if (contract.SchemaIssue is { } issue)
                    {
                        await ErrorAsync(context, 400, "invalid_request", "Invalid or unsupported JSON schema.",
                            "response_format.json_schema.schema", issue);
                        return;
                    }

                    body = JsonNode.Parse(document.RootElement.GetRawText())!.AsObject();
                    if (body["messages"] is not JsonArray { Count: > 0 } messages ||
                        messages[^1] is not JsonObject last || last["role"]?.GetValue<string>() != "user" ||
                        last["content"]?.GetValue<string>() is not { } prompt)
                    {
                        throw new JsonException();
                    }

                    stream = body["stream"]?.GetValue<bool>() ?? false;
                    if (body["stream_options"] is { } options)
                    {
                        if (!stream || options is not JsonObject opts || opts.Any(p => p.Key != "include_usage"))
                        {
                            throw new JsonException();
                        }

                        usage = options["include_usage"]?.GetValue<bool>() ?? false;
                    }

                    last["content"] = prompt + "\n" + contract.Instruction;
                    body.Remove("response_format");
                    body.Remove("stream_options");
                    body["stream"] = false;
                    if (body.Remove("roost_feedback", out var feedback) && feedback?.GetValueKind() != JsonValueKind.False)
                    {
                        string key = body["max_tokens"] is null ? "max_completion_tokens" : "max_tokens";
                        if (masks?.CountTokens is null || stream || body["stop"] is not null ||
                            body["model"]?.GetValue<string>() is not { Length: > 0 } model ||
                            body[key] is not JsonValue budget || !budget.TryGetValue<int>(out int limit) || limit < 1 ||
                            feedback?.GetValueKind() is not (JsonValueKind.True or JsonValueKind.String))
                        {
                            await ErrorAsync(context, 400, "invalid_request",
                                "Feedback requires masks, a model, a token limit and non-streaming JSON without stop strings.", "roost_feedback");
                            return;
                        }

                        feedbackModel = model;
                        if (feedback.GetValueKind() == JsonValueKind.String)
                        {
                            if (messages.Count != 1 || string.IsNullOrWhiteSpace(prompt))
                            {
                                await ErrorAsync(context, 400, "invalid_request", "Send only the new user feedback.", "messages");
                                return;
                            }

                            parent = masks.Claim(feedback.GetValue<string>(), model);
                            if (parent is null)
                            {
                                await ExpiredAsync(context);
                                return;
                            }

                            bool thinking = body["chat_template_kwargs"]?["enable_thinking"]?.GetValue<bool>() ?? false;
                            int extra = masks.CountTokens(MaskDirectory.Suffix(last["content"]!.GetValue<string>(), thinking));
                            int room = (Qwen4Assets.Blocks * Qwen4Assets.BlockSize) - parent.Prefix - extra;
                            if (room < 1)
                            {
                                await ErrorAsync(context, 400, "prompt_too_long", "Feedback exceeds the remaining context.", "messages");
                                return;
                            }

                            body[key] = Math.Min(limit, room);
                        }
                    }
                }
            }
            catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException)
            {
                await ErrorAsync(context, 400, "invalid_request",
                    "Invalid response_format, stream options or message. Use json_object or a supported named json_schema and end with user text.", "response_format");
                return;
            }

            if (body is null || contract is null)
            {
                await next(context);
                return;
            }

            await GenerateAsync(context, next, body, contract, stream, usage, masks, feedbackModel, parent);
        }
    }

    private static async Task GenerateAsync(HttpContext context, RequestDelegate next, JsonObject body,
        JsonContract contract, bool stream, bool usage, MaskDirectory? masks, string? feedbackModel, MaskDirectory.Ticket? parent)
    {
        var response = context.Response;
        var ct = context.RequestAborted;
        JsonObject? previous = null;
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            using var captured = new MemoryStream();
            using var registration = masks?.Begin(contract.Schema, parent);
            await CaptureAsync(context, next, body, captured);
            ct.ThrowIfCancellationRequested();
            captured.Position = 0;
            if (response.StatusCode != 200)
            {
                if (parent is not null && registration?.Status == Qwen4Assets.StaleFeedback)
                {
                    await ExpiredAsync(context);
                    return;
                }

                await captured.CopyToAsync(response.Body, ct);
                return;
            }

            var reply = JsonNode.Parse(captured)!.AsObject();
            var choice = reply["choices"]![0]!;
            var message = choice["message"]!.AsObject();
            int attempts = previous is null ? 1 : 2;
            if (choice["finish_reason"]?.GetValue<string>() != "stop")
            {
                await ErrorAsync(context, 422, "incomplete_output",
                    "Structured output did not finish. Check the context and generation budgets.", "max_tokens", attempts: attempts);
                return;
            }

            if (registration is not null)
            {
                if (registration.Mode is not { } mode)
                {
                    await ErrorAsync(context, 422, "incomplete_output",
                        "The worker did not confirm a constrained answer.", "response_format", attempts: attempts);
                    return;
                }

                response.Headers["X-Roost-Constraint"] = mode;
            }

            JsonIssue? failure = null;
            bool textOnly = message["tool_calls"] is null && message["content"] is not null;
            string? json = textOnly ? contract.Validate(message["content"]!.GetValue<string>(), out failure) : null;
            if (json is null)
            {
                if (parent is null && previous is null && textOnly && contract.Strict && reply["usage"] is JsonObject first &&
                    PrepareRetry(body, first, contract, failure))
                {
                    previous = first;
                    continue;
                }

                await ErrorAsync(context, 422, "invalid_output",
                    "The complete answer did not match the requested JSON format.", "response_format", failure, attempts);
                return;
            }

            if (feedbackModel is not null && reply["usage"] is JsonObject tokens)
            {
                int total = tokens["total_tokens"]!.GetValue<int>();
                if (parent is not null)
                {
                    tokens["prompt_tokens"] = tokens["prompt_tokens"]!.GetValue<int>() + parent.Prefix;
                    tokens["total_tokens"] = total + parent.Prefix;
                    tokens["prompt_tokens_details"] = new JsonObject { ["cached_tokens"] = parent.Prefix };
                }
                else
                {
                    // Usage includes the stop. Only the successful attempt is resident.
                    reply["roost_feedback"] = registration!.Offer(feedbackModel, total - 1);
                }
            }

            if (previous is not null)
            {
                var current = reply["usage"]!.AsObject();
                foreach (string key in new[] { "prompt_tokens", "completion_tokens", "total_tokens" })
                {
                    current[key] = checked(current[key]!.GetValue<int>() + previous[key]!.GetValue<int>());
                }

                current["validation_retries"] = 1;
            }

            message["content"] = json;
            if (!stream)
            {
                await response.WriteAsync(reply.ToJsonString(), ct);
                return;
            }

            response.ContentType = "text/event-stream";
            response.Headers.CacheControl = "no-cache";
            reply["object"] = "chat.completion.chunk";
            var counts = reply["usage"];
            reply.Remove("usage");
            choice.AsObject().Remove("message");
            choice["delta"] = message;
            choice["finish_reason"] = null;
            await EventAsync(response, reply, ct);
            choice["delta"] = new JsonObject();
            choice["finish_reason"] = "stop";
            await EventAsync(response, reply, ct);
            if (usage)
            {
                reply["choices"] = new JsonArray();
                reply["usage"] = counts;
                await EventAsync(response, reply, ct);
            }

            await response.WriteAsync("data: [DONE]\n\n", ct);
            return;
        }
    }

    // A strict schema with an explicit budget can spend unused completion tokens
    // on one new answer. Never put rejected text, generated keys or reasoning back
    // into the prompt. Leave space for the reminder in the shared context.
    private static bool PrepareRetry(JsonObject body, JsonObject usage, JsonContract contract, JsonIssue? issue)
    {
        string key = body["max_tokens"] is null ? "max_completion_tokens" : "max_tokens";
        if (body[key] is not JsonValue budget || !budget.TryGetValue<int>(out int limit) ||
            usage["completion_tokens"] is not JsonValue used || !used.TryGetValue<int>(out int count) ||
            usage["prompt_tokens"] is not JsonValue input || !input.TryGetValue<int>(out int prompt) ||
            usage["total_tokens"] is null || count <= 0 || count >= limit || prompt <= 0 ||
            issue is not { } reason || reason.Rule == "complexity")
        {
            return false;
        }

        int left = Math.Min(limit - count, (Qwen4Assets.Blocks * Qwen4Assets.BlockSize) - prompt - 128);
        if (left < 16)
        {
            return false;
        }

        const string Reminder = "Return only the JSON value that matches the schema. Preserve exact values when copying. " +
            "Escape literal backslashes, double quotes and newlines in JSON strings.";
        var last = body["messages"]!.AsArray()[^1]!;
        string text = last["content"]!.GetValue<string>();
        string guidance = reason.Rule == "json" ? Reminder : Reminder + " Check the " + reason.Rule + " constraint.";
        last["content"] = text.Insert(text.Length - contract.Instruction.Length, guidance + "\n");
        body[key] = left;
        return true;
    }

    private static async Task CaptureAsync(HttpContext context, RequestDelegate next, JsonObject body, MemoryStream captured)
    {
        var request = context.Request;
        var response = context.Response;
        var input = request.Body;
        var length = request.ContentLength;
        var output = response.Body;
        using var rewritten = new MemoryStream(Encoding.UTF8.GetBytes(body.ToJsonString()));
        try
        {
            request.Body = rewritten;
            request.ContentLength = rewritten.Length;
            response.Body = captured;
            await next(context);
        }
        finally
        {
            response.Body = output;
            request.Body = input;
            request.ContentLength = length;
            response.ContentLength = null;
        }
    }

    private static Task ExpiredAsync(HttpContext context) => ErrorAsync(context, 409, "feedback_expired",
        "The previous answer is no longer available. Resubmit the full conversation.", "roost_feedback");

    private static Task EventAsync(HttpResponse response, JsonObject chunk, CancellationToken ct) =>
        response.WriteAsync("data: " + chunk.ToJsonString() + "\n\n", ct);

    private static Task ErrorAsync(HttpContext context, int status, string code, string message, string? param,
        JsonIssue? issue = null, int attempts = 0)
    {
        context.Response.StatusCode = status;
        context.Response.ContentType = "application/json";
        var error = new JsonObject
        {
            ["message"] = message, ["code"] = code, ["param"] = param,
            ["type"] = status is 400 or 409 ? "invalid_request_error" : "invalid_output_error",
        };

        if (issue is { } problem)
        {
            error[status == 400 ? "schema_path" : "output_path"] = problem.Path;
            error["keyword"] = problem.Rule;
        }

        if (attempts > 0)
        {
            error["attempts"] = attempts;
        }

        return context.Response.WriteAsync(new JsonObject { ["error"] = error }.ToJsonString(), context.RequestAborted);
    }
}
