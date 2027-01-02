using System.Collections.Immutable;
using System.Security.Cryptography;

namespace Starlings.Roost.Strix;

// One immutable profile. The host checks the tokenizer and the worker checks both weight files.
internal static class Qwen4Assets
{
    internal const string Name = "qwen4-35b-a3b-abliterated";
    internal const string Model = Name + ".hgn";
    internal const string Table = Name + "-ngram.hgn";
    internal const string Draft = "qwen4-35b-a3b-drafter-v2.hgn";
    internal const string DraftHash = "db6da154237b1f6e4b33234ac9cbc62bc2052389c6d99ce3b0fdbefbc42b5d2c";
    internal static bool DraftEnabled => Environment.GetEnvironmentVariable("ROOST_STRIX_MTP") == "1";
    internal const string Tokenizer = "tokenizer/tokenizer.json";
    internal const string GrammarDirectory = "ROOST_STRIX_GRAMMAR_DIRECTORY";
    internal const byte SchemaMask = 1, JsonMask = 2, PartialMask = 3, StaleFeedback = 4;
    // Impossible as a UTF-8 schema prefix. Followed by the prior request id and resident length.
    internal const byte FeedbackMarker = 0xff;
    internal const int FeedbackBytes = 1 + sizeof(ulong) + sizeof(int);
    internal static string GrammarFile(string directory, ulong handle) =>
        Path.Combine(directory, handle.ToString("x16", System.Globalization.CultureInfo.InvariantCulture));
    internal const string ModelHash = "b1316f17e622439b1f1e004296c69e53b026055f1816e80210478f66ac39f49e";
    internal const string TableHash = "d9e6c9e3bd94bdba3be9e8e03bb2f45377a6e31ee74760b0e98b54bcdc2d6fd4";
    internal const string TokenizerHash = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e";
    internal const int StandardRows = 7;
    internal const int VerifyRows = 10;
    internal static bool CompactDraft => Environment.GetEnvironmentVariable("ROOST_STRIX_DRAFT_VOCAB") == "compact-98304";

    // One dense recurrent state, plus two banks of nine rank-one updates.
    internal static int DeltaFloats(bool drafting) =>
        (32 * 128 * 128) + (drafting ? 2 * (VerifyRows - 1) * 8192 : 0);

    internal const int ConvRing = 16;
    internal const int Blocks = 1024;
    internal const int BlockSize = 16;
    private static readonly string? TileMode = Environment.GetEnvironmentVariable("ROOST_STRIX_WMMA");
    internal static bool Tiles => TileMode is "1" or "long";
    internal static bool LongOnly => TileMode == "long";
    internal const int TileLimit = 512;
    internal static int TokensPerStep => Tiles ? TileLimit : 32;
    internal static int IndexRing => 2 * TokensPerStep;

    internal static ImmutableArray<byte> Digest(string path)
    {
        using var stream = File.OpenRead(path);
        return ImmutableArray.Create(SHA256.HashData(stream));
    }

    internal static bool Matches(string path, string digest) => Digest(path).AsSpan().SequenceEqual(Convert.FromHexString(digest));
}
