using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Starlings.Weights;

// The normal chat route still owns request validation, scheduling, streaming and
// sampling. Substitute request-local placeholders only after validating user text.
internal sealed class GemmaRequests : IDisposable
{
    private static readonly JsonDocumentOptions Options = new() { AllowDuplicateProperties = false };
    private readonly AsyncLocal<Pending?> _pending = new();
    private readonly SemaphoreSlim _slots = new(4);

    private sealed class Pending
    {
        internal List<MediaInput> Items { get; } = [];
        internal List<(string Key, string Text)> Replacements { get; } = [];
        internal int Remaining { get; private set; } = MediaInput.Limit;
        internal string? FileName { get; set; }

        internal string Add(MediaInput item)
        {
            if (item.Bytes.Length > Remaining || Items.Count == MediaInput.Items)
            {
                throw new InvalidDataException();
            }

            Remaining -= item.Bytes.Length;
            Items.Add(item);
            string key = Guid.NewGuid().ToString("N");
            // The worker prepares pixels once. The host needs only the grid to tokenize the prompt.
            string rendered = item.Kind switch
            {
                GemmaMedia.ImageToken => GemmaMedia.RenderImage(item.Width, item.Height),
                GemmaMedia.VideoToken => GemmaMedia.RenderImage(item.Width, item.Height, TimeSpan.FromMilliseconds(item.Milliseconds)),
                _ => item.Prepare().Render(),
            };
            Replacements.Add((key, rendered));
            return key;
        }

        internal string ConvertParts(JsonArray parts)
        {
            var text = new StringBuilder();
            foreach (var node in parts)
            {
                var part = node?.AsObject() ?? throw new JsonException();
                switch (part["type"]?.GetValue<string>())
                {
                    case "text" when part.Count == 2:
                        text.Append(part["text"]?.GetValue<string>() ?? throw new JsonException());
                        break;
                    case "image_url" when part.Count == 2 && part["image_url"] is JsonObject { Count: 1 } picture:
                        text.Append(Add(InlineMedia.Png(picture["url"]?.GetValue<string>() ?? throw new JsonException(), Remaining)));
                        break;
                    case "input_audio" when part.Count == 2 && part["input_audio"] is JsonObject { Count: 2 } audio
                        && audio["format"]?.GetValue<string>() == "wav":
                        text.Append(Add(InlineMedia.Wave(audio["data"]?.GetValue<string>() ?? throw new JsonException())));
                        break;
                    case "video" when part.Count == 2 && part["frames"] is JsonArray { Count: > 0 } frames:
                        int last = -1;
                        foreach (var entry in frames)
                        {
                            if (entry is not JsonObject { Count: 2 } frame ||
                                frame["timestamp_ms"]?.GetValue<int>() is not int ms || ms <= last)
                            {
                                throw new JsonException();
                            }

                            if (last >= 0)
                            {
                                text.Append(' ');
                            }

                            last = ms;
                            text.Append(Add(InlineMedia.Png(frame["url"]?.GetValue<string>() ?? throw new JsonException(), Remaining, ms)));
                        }

                        break;
                    default:
                        throw new JsonException();
                }
            }

            return text.ToString();
        }
    }

    internal GemmaRequests()
    {
        if (!OperatingSystem.IsLinux())
        {
            throw new PlatformNotSupportedException("Gemma media requires Linux shared memory.");
        }

        Root = Directory.CreateDirectory(Path.Combine("/dev/shm", "roost-gemma-" + Guid.NewGuid().ToString("N")),
            UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute).FullName;
    }

    internal string Root { get; }

    internal void Register(ulong handle)
    {
        if (_pending.Value is { } pending)
        {
            if (pending.FileName != null)
            {
                throw new InvalidOperationException("Expected one request per media submission.");
            }

            pending.FileName = MediaInput.Name(Root, handle);
            MediaInput.Save(pending.FileName, pending.Items);
        }
    }

    internal string Expand(string text)
    {
        if (_pending.Value is { } pending)
        {
            foreach (var (key, replacement) in pending.Replacements)
            {
                text = text.Replace(key, replacement, StringComparison.Ordinal);
            }
        }

        return text;
    }

    internal async Task HandleAsync(HttpContext context, RequestDelegate next)
    {
        var request = context.Request;
        if (!HttpMethods.IsPost(request.Method) ||
            !string.Equals(request.Path.Value?.TrimEnd('/'), "/v1/chat/completions", StringComparison.OrdinalIgnoreCase))
        {
            await next(context);
            return;
        }

        var ct = context.RequestAborted;
        var pending = new Pending();
        MemoryStream? body = null;
        await _slots.WaitAsync(ct);
        try
        {
            request.EnableBuffering(bufferThreshold: MediaInput.Limit, bufferLimit: MediaInput.Limit);
            try
            {
                if (request.ContentLength > MediaInput.Limit)
                {
                    throw new InvalidDataException();
                }

                var node = await JsonNode.ParseAsync(request.Body, documentOptions: Options, cancellationToken: ct);
                if (node?["messages"] is JsonArray messages)
                {
                    foreach (var message in messages)
                    {
                        if (message?["content"] is JsonArray parts && parts.Any(part => part?["type"]?.GetValue<string>() != "text"))
                        {
                            if (message["role"]?.GetValue<string>() != "user")
                            {
                                throw new JsonException();
                            }

                            message["content"] = pending.ConvertParts(parts);
                        }
                    }
                }

                if (pending.Items.Count > 0)
                {
                    body = new MemoryStream(JsonSerializer.SerializeToUtf8Bytes(node), writable: false);
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException or
                FormatException or InvalidOperationException or JsonException or OverflowException)
            {
                context.Response.StatusCode = StatusCodes.Status400BadRequest;
                await context.Response.WriteAsJsonAsync(new
                {
                    error = new
                    {
                        type = "invalid_request_error",
                        message = "Expected valid chat JSON and bounded inline PNG, mono PCM16 16 kHz WAV or timestamped PNG frames.",
                    },
                }, ct);
                return;
            }

            request.Body.Position = 0;
            if (body != null)
            {
                _pending.Value = pending;
                request.Body = body;
                request.ContentLength = body.Length;
                await next(context);
                return;
            }
        }
        finally
        {
            _pending.Value = null;
            body?.Dispose();
            if (pending.FileName != null)
            {
                File.Delete(pending.FileName);
            }

            _slots.Release();
        }

        await next(context);
    }

    public void Dispose()
    {
        _slots.Dispose();
        Directory.Delete(Root, recursive: true);
    }
}
