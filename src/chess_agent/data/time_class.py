
def classify_time_control(time_control):
    """Classify a chess.com PGN TimeControl header into a time class.

    Uses chess.com's own cutoffs (in base seconds, ignoring increment):
    bullet < 180 <= blitz < 600 <= rapid < 1800 <= classical.
    A "/" denotes a daily (correspondence) time control.
    """
    if not time_control:
        return "unknown"

    if "/" in time_control:
        return "daily"

    base_str = time_control.split("+")[0]

    try:
        base = int(base_str)
    except ValueError:
        return "unknown"

    if base < 180:
        return "bullet"
    elif base < 600:
        return "blitz"
    elif base < 1800:
        return "rapid"
    else:
        return "classical"
