using Gigatoken;
using System.Text;
using System.Globalization;

namespace Puli;

public sealed class Chat : IDisposable
{
    private readonly Tokenizer tokenizer;
    public Chat(string directory)
    {
        Checkpoint.CheckFile(directory, "tokenizer.json");
        Checkpoint.CheckFile(directory, "chat_template.jinja");
        tokenizer = Tokenizer.FromPretrained(Path.Combine(directory, "tokenizer.json"));
    }
    public int[] Encode(string text) => Array.ConvertAll(tokenizer.Encode(text), static i => (int)i);
    public string Decode(IEnumerable<int> tokens) => tokenizer.DecodeToString(tokens.ToArray());
    public ChatDecoder CreateDecoder(bool raw = false) => new(tokenizer, raw);

    public static string Prompt(string question, string strength = "low", DateOnly? date = null,
        IReadOnlyList<(string Question, string Answer)>? history = null)
    {

        int level = strength switch
        {
            "low" => 8,
            "medium" => 32,
            "high" => 256,
            "xhigh" => 512,
            _ => throw new ArgumentException("Unknown strength")
        };
        var today = (date ?? DateOnly.FromDateTime(DateTime.Now)).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
        static string Escape(string text) => text.Replace("<|", "< |").Replace("<image>", "< image>").Replace("<video>", "< video>");
        var body = new StringBuilder();
        if (history != null)
        {
            foreach (var turn in history)
            {
                body.Append(Escape(turn.Question)).Append("<|eot|><|start|>assistant to=user<|message|>")
                    .Append(Escape(turn.Answer)).Append("<|eot|><|start|>user<|message|>");
            }
        }
        body.Append(Escape(question));
        return $$"""
        <|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

        Knowledge cutoff: 2026-02-28.

        Current date: {{today}}.

        Reasoning strength: {{level}}.

        Use the appropriate recipient for each message:

        - "self": private reasoning and tool planning.
        - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
        - "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

        # Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>{{body}}<|eot|><|start|>assistant
        """;
    }
    public void Dispose() => tokenizer.Dispose();
}

/// <summary>Incremental UTF-8 and final-answer decoder. Create one per generation.</summary>
public sealed class ChatDecoder
{
    private readonly Tokenizer tokenizer;
    private readonly Decoder decoder = Encoding.UTF8.GetDecoder();
    private int matched;
    private static ReadOnlySpan<byte> Marker => " to=user<|message|>"u8;
    public bool Visible
    {
        get; private set;
    }
    internal ChatDecoder(Tokenizer tokenizer, bool raw)
    {
        this.tokenizer = tokenizer;
        Visible = raw;
    }

    public string Push(int id)
    {
        ReadOnlySpan<byte> bytes = tokenizer.Decode((ReadOnlySpan<int>)[id]);
        while (!Visible && !bytes.IsEmpty)
        {
            byte b = bytes[0];
            bytes = bytes[1..];
            matched = b == Marker[matched] ? matched + 1 : b == Marker[0] ? 1 : 0;
            Visible = matched == Marker.Length;
        }
        return bytes.IsEmpty ? string.Empty : Convert(bytes, false);
    }

    public string Finish() => Convert([], true);
    private string Convert(ReadOnlySpan<byte> bytes, bool flush)
    {
        Span<char> chars = bytes.Length < 500 ? stackalloc char[bytes.Length + 4] : new char[bytes.Length + 4];
        int length = decoder.GetChars(bytes, chars, flush);
        return new string(chars[..length]);
    }
}
