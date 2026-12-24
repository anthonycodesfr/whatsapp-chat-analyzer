import re
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np

# Common English stopwords to filter out from popular word analysis
STOPWORDS = {
    "the", "to", "and", "a", "of", "in", "is", "it", "you", "i", "that", "for",
    "on", "with", "this", "be", "at", "have", "from", "or", "by", "not", "but",
    "my", "me", "we", "are", "was", "so", "if", "your", "just", "can", "do",
    "all", "as", "an", "what", "up", "out", "about", "get", "go", "ok", "okay",
    "yeah", "yes", "no", "lol", "haha", "im", "dont", "like", "know", "media",
    "omitted", "message", "deleted", "u", "ur", "hai", "ka", "ke", "ki", "ko"
}

# Supports both 12-hour (AM/PM) and 24-hour WhatsApp export formats
LINE_PATTERN = re.compile(
    r'^\[?(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APMapm]{2})?)\]?\s[-–]?\s([^:]+?):\s(.*)$'
)

DATE_FORMATS = [
    "%d/%m/%y %I:%M %p", "%d/%m/%Y %I:%M %p",
    "%m/%d/%y %I:%M %p", "%m/%d/%Y %I:%M %p",
    "%d/%m/%y %H:%M",    "%d/%m/%Y %H:%M",
    "%d/%m/%y %H:%M:%S", "%d/%m/%Y %H:%M:%S",
    "%d-%m-%Y %H:%M",    "%d.%m.%Y %H:%M",
]

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def parse_timestamp(date_str: str, time_str: str):
    """Attempt multiple common WhatsApp date/time formats."""
    combined = f"{date_str} {time_str.upper().replace('\u202f', ' ').strip()}"
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(combined, fmt)
        except ValueError:
            continue
    return None


def load_chat(filepath: str) -> list[dict]:
    """Read a WhatsApp .txt export and handle multi-line messages."""
    messages = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            match = LINE_PATTERN.match(line)
            if match:
                date_str, time_str, sender, text = match.groups()
                dt = parse_timestamp(date_str, time_str)
                if dt is None:
                    continue
                messages.append({
                    "dt": dt,
                    "sender": sender.strip(),
                    "text": text.strip(),
                })
            elif messages:
                # Continuation of previous multi-line message
                messages[-1]["text"] += " " + line
    return messages


def analyze_chat(messages: list[dict]) -> dict:
    """Compute statistics, response behavior, word frequencies, and heatmap using NumPy."""
    if not messages:
        raise ValueError("No valid messages found. Check the chat file format.")

    senders = sorted({m["sender"] for m in messages})
    heatmap = np.zeros((7, 24), dtype=int)  # Rows: Mon-Sun, Cols: 00-23 hrs

    msg_counts = Counter()
    word_counts = defaultdict(Counter)
    total_words = Counter()
    char_lengths = defaultdict(list)
    questions_asked = Counter()
    media_counts = Counter()
    response_times = defaultdict(list)  # in minutes
    initiations = Counter()             # started conversation after >= 6 hr gap
    night_owl_msgs = Counter()          # 12 AM - 5 AM

    prev_msg = None
    for msg in messages:
        s = msg["sender"]
        text = msg["text"]
        dt = msg["dt"]

        # Heatmap update
        heatmap[dt.weekday(), dt.hour] += 1

        msg_counts[s] += 1
        if 0 <= dt.hour < 5:
            night_owl_msgs[s] += 1

        if "<media omitted>" in text.lower() or "image omitted" in text.lower():
            media_counts[s] += 1
        else:
            words = re.findall(r"[a-zA-Z]{2,}", text.lower())
            total_words[s] += len(words)
            char_lengths[s].append(len(text))
            if "?" in text:
                questions_asked[s] += 1
            for w in words:
                if w not in STOPWORDS:
                    word_counts[s][w] += 1

        # Response time & conversation initiation logic
        if prev_msg is not None:
            gap_mins = (dt - prev_msg["dt"]).total_seconds() / 60.0
            if gap_mins >= 360:  # 6 hours of silence = new conversation
                initiations[s] += 1
            elif prev_msg["sender"] != s and gap_mins > 0:
                response_times[s].append(gap_mins)
        else:
            initiations[s] += 1

        prev_msg = msg

    # NumPy-based metrics per participant
    stats = {}
    for s in senders:
        lengths = np.array(char_lengths[s]) if char_lengths[s] else np.array([0])
        r_times = np.array(response_times[s]) if response_times[s] else np.array([])

        avg_len = float(np.mean(lengths))
        median_reply = float(np.median(r_times)) if r_times.size > 0 else None
        fast_replies = int(np.sum(r_times <= 5)) if r_times.size > 0 else 0
        night_ratio = (night_owl_msgs[s] / msg_counts[s]) * 100 if msg_counts[s] else 0.0

        stats[s] = {
            "messages": msg_counts[s],
            "words": total_words[s],
            "media": media_counts[s],
            "avg_chars": avg_len,
            "questions": questions_asked[s],
            "initiations": initiations[s],
            "median_reply_min": median_reply,
            "fast_replies": fast_replies,
            "night_pct": night_ratio,
            "top_words": word_counts[s].most_common(5),
        }

    return {"stats": stats, "heatmap": heatmap, "total": len(messages), "senders": senders}


def assign_archetype(s_stat: dict, all_stats: dict) -> str:
    """Assign a personality archetype based on relative messaging behavior."""
    avg_chars = s_stat["avg_chars"]
    med_reply = s_stat["median_reply_min"]
    night_pct = s_stat["night_pct"]
    q_rate = s_stat["questions"] / max(s_stat["messages"], 1)

    max_msgs = max(v["messages"] for v in all_stats.values())
    max_init = max(v["initiations"] for v in all_stats.values())

    if night_pct >= 20:
        return "🌙 The Night Owl (Most active between 12 AM – 5 AM)"
    if med_reply is not None and med_reply <= 3:
        return "⚡ The Speed Texter (Lightning-fast replies)"
    if avg_chars >= 65:
        return "📖 The Storyteller (Long, detailed messages)"
    if q_rate >= 0.20:
        return "🕵️ The Curious Mind (Frequent question asker)"
    if s_stat["initiations"] == max_init and len(all_stats) > 1:
        return "🚀 The Conversation Starter (Breaks the silence)"
    if s_stat["messages"] == max_msgs:
        return "💬 The Chatterbox (Highest overall volume)"
    if med_reply is not None and med_reply > 45:
        return "🧘 The Chill Responder (Takes their time to reply)"
    return "⚖️ The Balanced Conversationalist"


def render_heatmap(heatmap: np.ndarray) -> str:
    """Generate a terminal-friendly 7x24 activity heatmap using NumPy normalization."""
    shades = " ░▒▓█"
    max_val = np.max(heatmap)
    lines = ["     " + "".join(f"{h:02d} " for h in range(0, 24, 2))]

    for d_idx, day in enumerate(DAYS):
        row_chars = []
        for h in range(24):
            val = heatmap[d_idx, h]
            if max_val == 0 or val == 0:
                row_chars.append(shades[0])
            else:
                idx = int(np.ceil((val / max_val) * (len(shades) - 1)))
                row_chars.append(shades[min(idx, len(shades) - 1)])
        # Join pairs of hours nicely to align with header
        row_str = "".join(c * 1 + " " if i % 2 == 0 else c for i, c in enumerate(row_chars))
        lines.append(f"{day}: {row_str}")

    peak_day, peak_hour = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    lines.append(f"\nLegend: ' ' (0)  '░' (low)  '▒' (med)  '▓' (high)  '█' (peak: {max_val} msgs)")
    lines.append(f"Peak Activity Slot: {DAYS[peak_day]} at {peak_hour:02d}:00–{peak_hour:02d}:59")
    return "\n".join(lines)


def generate_report(results: dict, output_file: str = "report.txt"):
    """Format and print/save the complete analytical report."""
    stats = results["stats"]
    total = results["total"]
    heatmap = results["heatmap"]

    report = []
    report.append("=" * 65)
    report.append("           WHATSAPP CHAT ANALYTICAL REPORT")
    report.append("=" * 65)
    report.append(f"Total Messages Analyzed : {total}")
    report.append(f"Total Participants      : {len(results['senders'])}")
    report.append("-" * 65)

    for sender, st in stats.items():
        pct = (st["messages"] / total) * 100
        med_reply = f"{st['median_reply_min']:.1f} min" if st["median_reply_min"] is not None else "N/A"
        top_w = ", ".join(f"{w} ({c})" for w, c in st["top_words"]) or "None"
        archetype = assign_archetype(st, stats)

        report.append(f"\nParticipant: {sender}")
        report.append(f"  • Archetype          : {archetype}")
        report.append(f"  • Messages Sent      : {st['messages']} ({pct:.1f}%) | Media: {st['media']}")
        report.append(f"  • Words / Avg Length : {st['words']} words | {st['avg_chars']:.1f} chars/msg")
        report.append(f"  • Median Reply Time  : {med_reply} | Fast Replies (≤5m): {st['fast_replies']}")
        report.append(f"  • Conv. Initiations  : {st['initiations']} | Questions Asked: {st['questions']}")
        report.append(f"  • Late-Night Activity: {st['night_pct']:.1f}% (12 AM – 5 AM)")
        report.append(f"  • Top Words          : {top_w}")

    report.append("\n" + "-" * 65)
    report.append("               WEEKLY ACTIVITY HEATMAP (7 x 24)")
    report.append("-" * 65)
    report.append(render_heatmap(heatmap))
    report.append("=" * 65)

    full_text = "\n".join(report)
    print(full_text)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(full_text)
    print(f"\nReport saved to '{output_file}'.")


if __name__ == "__main__":
    # Replace 'chat.txt' with the path to your exported WhatsApp file
    try:
        msgs = load_chat("chat.txt")
        results = analyze_chat(msgs)
        generate_report(results)
    except FileNotFoundError:
        print("Error: 'chat.txt' not found. Export a WhatsApp chat and save it as 'chat.txt'.")