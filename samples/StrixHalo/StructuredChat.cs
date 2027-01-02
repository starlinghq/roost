using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;
using Starlings.Roost.Strix;

/// <summary>Validate the complete chat message before any JSON content reaches the caller.</summary>
internal static class StructuredChat
{
    internal static async Task HandleAsync(HttpContext context, RequestDelegate next)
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

            var response = context.Response;
            var input = request.Body;
            var length = request.ContentLength;
            var output = response.Body;
            using var rewritten = new MemoryStream(Encoding.UTF8.GetBytes(body.ToJsonString()));
            using var captured = new MemoryStream();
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
            }

            ct.ThrowIfCancellationRequested();
            captured.Position = 0;
            if (response.StatusCode != 200)
            {
                await captured.CopyToAsync(output, ct);
                return;
            }

            response.ContentLength = null;
            var reply = JsonNode.Parse(captured)!.AsObject();
            var choice = reply["choices"]![0]!;
            var message = choice["message"]!.AsObject();
            if (choice["finish_reason"]?.GetValue<string>() != "stop")
            {
                await ErrorAsync(context, 422, "incomplete_output",
                    "Structured output did not finish. Check the context and generation budgets.", "max_tokens");
                return;
            }

            if (message["tool_calls"] != null || message["content"]?.GetValue<string>() is not { } content ||
                contract.Validate(content) is not { } json)
            {
                await ErrorAsync(context, 422, "invalid_output",
                    "The complete answer did not match the requested JSON format.", "response_format");
                return;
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
        }
    }

    private static Task EventAsync(HttpResponse response, JsonObject chunk, CancellationToken ct) =>
        response.WriteAsync("data: " + chunk.ToJsonString() + "\n\n", ct);

    private static Task ErrorAsync(HttpContext context, int status, string code, string message, string? param)
    {
        context.Response.StatusCode = status;
        context.Response.ContentType = "application/json";
        var error = new JsonObject
        {
            ["message"] = message, ["code"] = code, ["param"] = param,
            ["type"] = status == 400 ? "invalid_request_error" : "invalid_output_error",
        };
        return context.Response.WriteAsync(new JsonObject { ["error"] = error }.ToJsonString(), context.RequestAborted);
    }
}
